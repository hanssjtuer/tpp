// On-contour feature extraction and global, topology-constrained feature association.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <vector>
#include <pcl/search/kdtree.h>
#include "geometry_output.hpp"
#include "section_trace.hpp"

namespace tpp::continuity
{
using Vec=CurvePoint;
struct Section {
  int id=0,band=0,curve=0,station=0;
  Vec origin=Vec::Zero(),axis=Vec::UnitY();
  std::vector<Vec> points,normals;
  std::vector<int> faces;
  std::vector<double> arc;
};
inline constexpr double kMaxNormalIntersectionDistance=0.10; // metres, on EACH ray
struct NormalIntersection {
  bool valid=false,forward=false;
  double left_distance=0,right_distance=0,residual=0;
  Vec left_origin=Vec::Zero(),right_origin=Vec::Zero();
  Vec left_normal=Vec::Zero(),right_normal=Vec::Zero(),point=Vec::Zero();
  std::string reason="insufficient_flank_support";
};
struct Feature {
  int id=0,section=0,band=0,curve=0,station=0,node=0,face=0,kind=0;
  Vec point=Vec::Zero(),axis=Vec::UnitY();
  double angle=0,wide_angle=0,width=0,quality=0;
  bool rounded=false;
  NormalIntersection rays;
  int vote_support=0,vote_total=0;
};
inline double median(std::vector<double> values) {
  if(values.empty())return 0;
  auto m=values.begin()+values.size()/2;std::nth_element(values.begin(),m,values.end());return *m;
}
inline Vec at(const Section& s,double arc) {
  arc=std::clamp(arc,0.,s.arc.back());
  const auto end=std::upper_bound(s.arc.begin(),s.arc.end(),arc);
  const std::size_t i=std::min<std::size_t>(std::max<std::ptrdiff_t>(0,end-s.arc.begin()-1),s.points.size()-2);
  const double t=(arc-s.arc[i])/std::max(1e-20,s.arc[i+1]-s.arc[i]);
  return s.points[i]+t*(s.points[i+1]-s.points[i]);
}
// Intersect positioned, directed outward rays in the section plane. Infinite-line
// intersections behind either origin do not identify a converging pair of rays.
inline NormalIntersection intersectNormalRays(const Vec& left,const Vec& nl,const Vec& right,
    const Vec& nr,const Vec& axis,double scale) {
  NormalIntersection out;out.left_origin=left;out.right_origin=right;
  if(!left.allFinite()||!right.allFinite()||!nl.allFinite()||!nr.allFinite()||
     !axis.allFinite()||axis.norm()<1e-12) {out.reason="invalid_normal_rays";return out;}
  const Vec plane=axis.normalized();
  Vec a=nl-plane*plane.dot(nl),b=nr-plane*plane.dot(nr);
  if(a.norm()<1e-12||b.norm()<1e-12){out.reason="unresolved_outside_normals";return out;}
  a.normalize();b.normalize();out.left_normal=a;out.right_normal=b;
  const double determinant=plane.dot(a.cross(b));
  // Dimensionless numerical conditioning guard, not an opening-angle threshold.
  if(std::abs(determinant)<1e-8){out.reason="parallel_or_antiparallel_normals";return out;}
  const Vec delta=right-left;
  out.left_distance=plane.dot(delta.cross(b))/determinant;
  out.right_distance=plane.dot(delta.cross(a))/determinant;
  const Vec qa=left+out.left_distance*a,qb=right+out.right_distance*b;
  out.residual=(qa-qb).norm();out.point=.5*(qa+qb);
  if(!out.point.allFinite()||out.residual>1e-8*std::max(scale,delta.norm())) {
    out.reason="nonintersecting_normal_rays";return out;
  }
  out.valid=true;
  const double epsilon=1e-9*std::max(scale,delta.norm());
  out.forward=out.left_distance>epsilon&&out.right_distance>epsilon;
  out.reason=out.forward?"forward_normal_intersection":
      out.left_distance< -epsilon&&out.right_distance< -epsilon?"reverse_normal_intersection":
      "intersection_not_forward_on_both_rays";
  if(out.forward&&std::max(out.left_distance,out.right_distance)>kMaxNormalIntersectionDistance)
    out.reason="normal_intersection_beyond_10cm";
  return out;
}
inline NormalIntersection normalIntersection(const Section& s,double lo,double hi,double scale) {
  NormalIntersection result;
  if(s.points.size()<3||s.arc.size()!=s.points.size()||s.normals.size()+1!=s.points.size()||
     !std::isfinite(scale)||scale<=0)return result;
  const double left_lo=std::max(0.,lo-2*scale),left_hi=lo-scale;
  const double right_lo=hi+scale,right_hi=std::min(s.arc.back(),hi+2*scale);
  if(left_hi-left_lo<.5*scale||right_hi-right_lo<.5*scale)return result;
  const auto flankNormal=[&](double begin,double end) {
    Vec normal=Vec::Zero();double support=0;
    for(std::size_t j=0;j<s.normals.size();++j) {
      const double w=std::max(0.,std::min(s.arc[j+1],end)-std::max(s.arc[j],begin));
      normal+=w*s.normals[j];support+=w;
    }
    normal-=s.axis*s.axis.dot(normal);
    if(normal.norm()<.1*support||support<=0)return Vec(Vec::Zero());
    return Vec(normal.normalized());
  };
  const Vec na=flankNormal(left_lo,left_hi),nb=flankNormal(right_lo,right_hi);
  if(na.norm()<.5||nb.norm()<.5){result.reason="unresolved_outside_normals";return result;}
  // Origins remain on the observed contour, at each supported arc interval midpoint.
  return intersectNormalRays(at(s,.5*(left_lo+left_hi)),na,at(s,.5*(right_lo+right_hi)),nb,s.axis,scale);
}
inline bool retainedByNormals(const Feature& f) {
  return f.rays.valid&&f.rays.forward&&
      f.rays.left_distance<=kMaxNormalIntersectionDistance&&
      f.rays.right_distance<=kMaxNormalIntersectionDistance;
}
// A single station's forward intersection is trusted only when most of the features matched to
// it in the neighbouring stations, itself included, intersect forward as well. On an irregular
// mesh single stations disagree; a persistent feature does not. Returns the dropped count.
inline int alongTrackVote(std::vector<Feature>& features,double radius,int window=2) {
  using Cloud=pcl::PointCloud<pcl::PointXYZ>;
  auto cloud=Cloud::Ptr(new Cloud);
  for(const auto& f:features)cloud->push_back(pcl::PointXYZ(f.point.x(),f.point.y(),f.point.z()));
  pcl::search::KdTree<pcl::PointXYZ> tree;tree.setInputCloud(cloud);
  std::vector<int> neighbors;std::vector<float> distances;int dropped=0;
  for(std::size_t i=0;i<features.size();++i) {
    auto& f=features[i];
    if(!retainedByNormals(f))continue;
    std::map<int,std::pair<int,float>> matched{{0,{static_cast<int>(i),0}}};
    tree.radiusSearch(static_cast<int>(i),radius,neighbors,distances);
    for(std::size_t k=0;k<neighbors.size();++k) {
      const auto& g=features[neighbors[k]];const int offset=g.station-f.station;
      if(offset==0||std::abs(offset)>window||g.curve!=f.curve||!g.rays.valid)continue;
      const auto found=matched.find(offset);
      if(found==matched.end()||distances[k]<found->second.second)matched[offset]={neighbors[k],distances[k]};
    }
    f.vote_total=static_cast<int>(matched.size());
    for(const auto& [_,m]:matched)f.vote_support+=retainedByNormals(features[m.first]);
    if(2*f.vote_support<f.vote_total)++dropped;
  }
  return dropped;
}
struct WeldChain {std::vector<int> points;bool closed=false;};
// Display-only joining of consecutive welding points. Points link to their nearest acceptable
// neighbours on either side, skipping points of the same section and points whose torch approach
// direction disagrees. The chains only order points for drawing and do not decide what a weld is.
inline std::vector<WeldChain> chainWelds(const std::vector<Feature>& kept,double radius,double close_radius) {
  std::vector<WeldChain> chains;if(kept.empty())return chains;
  const auto approach=[&](int i) {
    const auto& r=kept[i].rays;const Vec v=r.left_normal+r.right_normal;
    return v.norm()>1e-12?Vec(v.normalized()):Vec::Zero();
  };
  // Each point links to its nearest acceptable point and to the nearest one on the other side,
  // so evenly spaced points form a chain instead of separate pairs.
  std::vector<std::vector<int>> links(kept.size());
  const auto acceptable=[&](std::size_t a,std::size_t b) {
    return a!=b&&kept[a].section!=kept[b].section&&approach(a).dot(approach(b))>=.5;
  };
  for(std::size_t a=0;a<kept.size();++a) {
    int first=-1,second=-1;double best_first=radius,best_second=radius;
    for(std::size_t b=0;b<kept.size();++b) {
      if(!acceptable(a,b))continue;
      const double d=(kept[b].point-kept[a].point).norm();
      if(d<best_first) {best_first=d;first=static_cast<int>(b);}
    }
    if(first<0)continue;
    const Vec direction=kept[first].point-kept[a].point;
    for(std::size_t b=0;b<kept.size();++b) {
      if(!acceptable(a,b)||(kept[b].point-kept[a].point).dot(direction)>0)continue;
      const double d=(kept[b].point-kept[a].point).norm();
      if(d<best_second) {best_second=d;second=static_cast<int>(b);}
    }
    for(int b:{first,second})if(b>=0&&a<static_cast<std::size_t>(b)) {links[a].push_back(b);links[b].push_back(static_cast<int>(a));}
  }
  std::vector<bool> visited(kept.size());
  for(std::size_t begin=0;begin<kept.size();++begin) {
    if(visited[begin])continue;
    std::vector<int> component{static_cast<int>(begin)};visited[begin]=true;
    for(std::size_t at=0;at<component.size();++at)
      for(int next:links[component[at]])if(!visited[next]) {visited[next]=true;component.push_back(next);}
    // Walk from an end point so that consecutive entries are linked.
    int start=component.front();
    for(int p:component)if(links[p].size()<links[start].size())start=p;
    std::vector<bool> pending(kept.size(),false);
    for(int p:component)pending[p]=true;
    WeldChain chain;int at=start,from=-1;
    for(;;) {
      pending[at]=false;chain.points.push_back(at);
      int next=-1;for(int p:links[at])if(p!=from&&pending[p]) {next=p;break;}
      if(next<0)break;
      from=at;at=next;
    }
    for(int p:component)if(pending[p])chain.points.push_back(p);
    chain.closed=chain.points.size()>=5&&(kept[chain.points.back()].point-kept[chain.points.front()].point).norm()<close_radius;
    chains.push_back(std::move(chain));
  }
  std::stable_sort(chains.begin(),chains.end(),[](const WeldChain& a,const WeldChain& b) {return a.points.size()>b.points.size();});
  return chains;
}
inline std::vector<Feature> features(Section s,double scale) {
  std::vector<Feature> result;
  if(s.points.size()<3||s.faces.size()+1!=s.points.size()||s.normals.size()!=s.faces.size())return result;
  s.arc.assign(s.points.size(),0);
  for(std::size_t i=1;i<s.points.size();++i)s.arc[i]=s.arc[i-1]+(s.points[i]-s.points[i-1]).norm();
  if(s.arc.back()<2*scale)return result;
  struct Turn {double small=0,large=0;int sign=0;};
  std::vector<Turn> turns(s.points.size());
  std::vector<double> local_noise;
  const auto turn=[&](std::size_t i,double w) {
    Vec a=s.points[i]-at(s,s.arc[i]-w),b=at(s,s.arc[i]+w)-s.points[i];
    if(a.norm()<1e-12||b.norm()<1e-12)return std::pair<double,Vec>{0,Vec::Zero()};
    a.normalize();b.normalize();
    return std::pair<double,Vec>{std::atan2(a.cross(b).norm(),std::clamp(a.dot(b),-1.,1.)),b-a};
  };
  for(std::size_t i=1;i+1<s.points.size();++i) {
    const auto small=turn(i,scale),large=turn(i,2*scale);
    local_noise.push_back(small.first);
    Vec normal=Vec::Zero();double weight=0;
    for(std::size_t j=0;j<s.faces.size();++j) {
      const double w=std::max(0.,std::min(s.arc[j+1],s.arc[i]+scale)-std::max(s.arc[j],s.arc[i]-scale));
      normal+=w*s.normals[j];weight+=w;
    }
    normal-=s.axis*s.axis.dot(normal);
    if(normal.norm()<.1*weight)continue;
    normal.normalize();
    const double dot=small.second.dot(normal),wide_dot=large.second.dot(normal);
    if(std::abs(dot)<1e-8||dot*wide_dot<=0)continue;
    turns[i]={small.first,large.first,dot>0?1:-1};
  }
  const double noise=median(local_noise);
  std::vector<double> deviations;for(double v:local_noise)deviations.push_back(std::abs(v-noise));
  const double floor=5*M_PI/180;
  const double threshold=std::max(floor,noise+2*median(deviations));
  std::vector<std::size_t> order;
  for(std::size_t i=1;i+1<s.points.size();++i)
    if(s.arc[i]>=scale&&s.arc.back()-s.arc[i]>=scale&&turns[i].sign&&turns[i].small>=threshold)
      order.push_back(i);
  std::sort(order.begin(),order.end(),[&](auto a,auto b){
    if(turns[a].small!=turns[b].small)return turns[a].small>turns[b].small;
    return std::abs(s.arc[a]-s.arc.back()/2)<std::abs(s.arc[b]-s.arc.back()/2);
  });
  std::vector<bool> consumed(s.points.size());
  for(auto peak:order) {
    if(consumed[peak])continue;
    // A rounded plateau is one feature interval, not many arbitrary peak vertices.
    std::size_t lo=peak,hi=peak;
    while(lo>1&&turns[lo-1].sign==turns[peak].sign&&turns[lo-1].small>=.5*turns[peak].small)--lo;
    while(hi+2<s.points.size()&&turns[hi+1].sign==turns[peak].sign&&turns[hi+1].small>=.5*turns[peak].small)++hi;
    double moment=0,total=0;
    for(std::size_t i=lo;i<=hi;++i) {
      const double w=turns[i].small*.5*(s.arc[i+1]-s.arc[i-1]);moment+=w*s.arc[i];total+=w;
    }
    const double center=total>0?moment/total:s.arc[peak];
    std::size_t node=lo;
    for(std::size_t i=lo;i<=hi;++i)if(std::abs(s.arc[i]-center)<std::abs(s.arc[node]-center))node=i;
    for(std::size_t i=1;i+1<s.points.size();++i)
      if(s.arc[i]>=s.arc[lo]-scale&&s.arc[i]<=s.arc[hi]+scale)consumed[i]=true;
    Feature f;f.section=s.id;f.band=s.band;f.curve=s.curve;f.station=s.station;f.node=static_cast<int>(node);
    f.face=s.faces[node-1];f.point=s.points[node];f.axis=s.axis;f.kind=turns[peak].sign;
    f.angle=turns[peak].small;f.wide_angle=turns[peak].large;f.width=s.arc[hi]-s.arc[lo];
    f.quality=f.angle/(f.angle+threshold);f.rounded=f.width>scale;
    f.rays=normalIntersection(s,s.arc[lo],s.arc[hi],scale);
    if(f.rays.valid&&f.rays.forward)f.kind=1;
    else if(f.rays.valid&&f.rays.left_distance<0&&f.rays.right_distance<0)f.kind=-1;
    result.push_back(f);
  }
  return result;
}

struct SurfaceSegment {Vec a,b;int face=0;};
class Surface {
  const pcl::PointCloud<pcl::PointNormal>& cloud;
  const MeshTriangles& triangles;
  SectionTopology topology;
public:
  std::vector<int> component;
  Surface(const pcl::PointCloud<pcl::PointNormal>& c,const MeshTriangles& t):cloud(c),triangles(t),topology(buildSectionTopology(t)),component(t.size(),-1) {
    int id=0;
    for(std::size_t seed=0;seed<t.size();++seed)if(component[seed]<0) {
      std::vector<int> queue{static_cast<int>(seed)};component[seed]=id++;
      for(std::size_t i=0;i<queue.size();++i)
        for(int next:topology.across[queue[i]])if(next>=0&&component[next]<0){component[next]=component[seed];queue.push_back(next);}
    }
  }
  bool adjacent(int a,int b)const {
    if(a==b)return true;
    return std::find(topology.across[a].begin(),topology.across[a].end(),b)!=topology.across[a].end();
  }
  bool corridor(const Feature& a,const Feature& b,double mesh_scale,std::vector<SurfaceSegment>* output=nullptr)const {
    if(component.at(a.face)!=component.at(b.face))return false;
    const Vec chord=b.point-a.point;
    const double length=chord.norm();if(length<1e-12)return adjacent(a.face,b.face);
    const Vec axis=chord/length;
    const auto vertex=[&](int id)->Vec{return cloud[id].getVector3fMap().cast<double>();};
    struct Parent {int face=-1;std::array<int,2> edge{};};
    std::map<int,Parent> parent;parent[a.face]={a.face,{}};
    std::vector<int> queue{a.face};
    for(std::size_t h=0;h<queue.size()&&!parent.count(b.face);++h) {
      const int face=queue[h];
      for(int edge=0;edge<3;++edge) {
        const int next=topology.across[face][edge];
        if(next<0||parent.count(next))continue;
        const auto& tri=triangles[next];
        const Vec center=(vertex(tri[0])+vertex(tri[1])+vertex(tri[2]))/3;
        const double s=(center-a.point).dot(axis);
        const double distance=(center-a.point-std::clamp(s,0.,length)*axis).norm();
        if(distance>length+3*mesh_scale||s< -3*mesh_scale||s>length+3*mesh_scale)continue;
        const auto& current=triangles[face];
        parent[next]={face,{current[edge],current[(edge+1)%3]}};queue.push_back(next);
      }
    }
    if(!parent.count(b.face))return false;
    std::vector<int> route;
    for(int f=b.face;f!=a.face;f=parent.at(f).face)route.push_back(f);
    std::reverse(route.begin(),route.end());
    std::vector<SurfaceSegment> result;
    Vec point=a.point;int face=a.face;double total=0;
    for(int next:route) {
      const auto e=parent.at(next).edge;const Vec p=vertex(e[0]),v=vertex(e[1])-p;
      const Vec perpendicular=v-axis*v.dot(axis);
      const double t=perpendicular.squaredNorm()>1e-24?std::clamp((a.point-p).dot(perpendicular)/perpendicular.squaredNorm(),0.,1.):.5;
      const Vec portal=p+t*v;
      total+=(portal-point).norm();
      if((portal-point).norm()>1e-12)result.push_back({point,portal,face});
      point=portal;face=next;
    }
    total+=(b.point-point).norm();if((b.point-point).norm()>1e-12)result.push_back({point,b.point,face});
    if(total>2.5*length+2*mesh_scale)return false;
    if(output)*output=std::move(result);
    return true;
  }
};
struct Edge {int a=0,b=0,pa=0,pb=0;double distance=0,cost=0;bool selected=false,inferred=false;std::string reason="unselected";};
struct Track {std::vector<int> nodes,edges;bool closed=false;double length=0;};
struct Assembly {std::vector<Feature> nodes;std::vector<std::vector<int>> observations;std::vector<Edge> edges;std::vector<Track> tracks;};

inline Assembly assemble(const std::vector<Feature>& observations,const Surface& surface,double step,double mesh_scale,
    const std::set<std::pair<int,int>>& normal_barriers={},
    const std::vector<Feature>& rejected_normals={}) {
  Assembly out;if(observations.empty())return out;
  using Cloud=pcl::PointCloud<pcl::PointXYZ>;
  auto cloud=Cloud::Ptr(new Cloud);
  for(const auto& f:observations)cloud->push_back(pcl::PointXYZ(f.point.x(),f.point.y(),f.point.z()));
  pcl::search::KdTree<pcl::PointXYZ> tree;tree.setInputCloud(cloud);
  std::vector<int> parent(observations.size());std::iota(parent.begin(),parent.end(),0);
  const auto find=[&](int a){while(parent[a]!=a)a=parent[a];return a;};
  std::vector<std::set<int>> membership;for(const auto& f:observations)membership.push_back({f.section});
  std::vector<int> neighbors;std::vector<float> distances;
  const double merge_radius=.25*std::min(step,mesh_scale);
  for(std::size_t i=0;i<observations.size();++i) {
    tree.radiusSearch(static_cast<int>(i),merge_radius,neighbors,distances);
    for(int j:neighbors)if(j>static_cast<int>(i)) {
      const auto& a=observations[i];const auto& b=observations[j];
      if(a.section==b.section||a.kind!=b.kind||std::abs(a.axis.dot(b.axis))<.95||
         !surface.adjacent(a.face,b.face)||std::abs(a.angle-b.angle)>.25)continue;
      int x=find(i),y=find(j);if(x==y)continue;
      bool overlap=false;for(int s:membership[x])overlap|=membership[y].count(s)>0;
      if(overlap)continue;
      if(observations[y].quality>observations[x].quality)std::swap(x,y);
      parent[y]=x;membership[x].insert(membership[y].begin(),membership[y].end());
    }
  }
  std::map<int,int> index;
  for(std::size_t i=0;i<observations.size();++i) {
    const int root=find(i);
    if(!index.count(root)) {index[root]=out.nodes.size();out.nodes.push_back(observations[root]);out.observations.emplace_back();}
    out.observations[index[root]].push_back(i);
  }
  cloud.reset(new Cloud);for(const auto& f:out.nodes)cloud->push_back(pcl::PointXYZ(f.point.x(),f.point.y(),f.point.z()));
  tree.setInputCloud(cloud);
  std::map<int,std::map<int,std::vector<const Feature*>>> rejected_by_curve;
  for(const auto& f:rejected_normals)rejected_by_curve[f.curve][f.station].push_back(&f);
  const double radius=8*std::max(step,mesh_scale);
  std::vector<std::vector<int>> incident(out.nodes.size());
  for(std::size_t i=0;i<out.nodes.size();++i) {
    tree.radiusSearch(static_cast<int>(i),radius,neighbors,distances);
    for(int j:neighbors)if(j>static_cast<int>(i)) {
      const auto& a=out.nodes[i];const auto& b=out.nodes[j];const Vec delta=b.point-a.point;
      const double length=delta.norm();if(length<.1*step||a.section==b.section||a.kind!=b.kind)continue;
      if(surface.component[a.face]!=surface.component[b.face])continue;
      const Vec direction=delta/length;
      const double align_a=std::abs(direction.dot(a.axis)),align_b=std::abs(direction.dot(b.axis));
      if(align_a<.6||align_b<.6||std::abs(a.axis.dot(b.axis))<.7)continue;
      const double shape=std::abs(a.angle-b.angle)+.5*std::abs(a.wide_angle-b.wide_angle);
      if(shape>M_PI/3)continue;
      Edge e;e.a=i;e.b=j;e.distance=length;e.pa=direction.dot(a.axis)>0?1:0;e.pb=direction.dot(b.axis)>0?0:1;
      e.cost=length/step+2*(2-align_a-align_b)+shape+2-a.quality-b.quality;
      const bool consecutive=a.curve==b.curve && std::abs(a.station-b.station)==1;
      e.inferred=!consecutive && length>1.5*step;
      bool blocked=false;
      if(a.curve==b.curve) {
        const int lo=std::min(a.station,b.station),hi=std::max(a.station,b.station);
        const auto barrier=normal_barriers.lower_bound({a.curve,lo+1});
        // Across a loop's artificial origin, a short spatial link can have a very
        // large station-index jump. Do not treat the entire loop as its gap.
        const bool local_index_range=(hi-lo)*step<=radius+step;
        blocked=local_index_range&&barrier!=normal_barriers.end()&&barrier->first==a.curve&&barrier->second<hi;
        // A section may retain another, unrelated corner. Its rejected corner still
        // blocks a proposed link that passes through that particular measured feature.
        const auto curve=rejected_by_curve.find(a.curve);
        if(!blocked&&curve!=rejected_by_curve.end())
          for(auto it=curve->second.upper_bound(lo);it!=curve->second.end()&&it->first<hi&&!blocked;++it)
            for(const Feature* f:it->second) {
              const double along=(f->point-a.point).dot(direction);
              const double tolerance=std::max(mesh_scale,.5*f->width);
              if(along>0&&along<length&&(f->point-a.point-along*direction).norm()<=tolerance) {blocked=true;break;}
            }
      }
      if(blocked)e.reason="normal_filtered_barrier";
      else {incident[i].push_back(out.edges.size());incident[j].push_back(out.edges.size());}
      out.edges.push_back(e);
    }
  }
  // Finite-horizon forward/backward support rewards features that persist over many sections.
  std::vector<std::array<double,2>> messages(out.nodes.size(),{0,0});
  for(int iteration=0;iteration<8;++iteration) {
    auto next=messages;
    for(std::size_t i=0;i<out.nodes.size();++i) {
      next[i]={0,0};
      for(int ei:incident[i]) {
        const auto& e=out.edges[ei];const bool first=e.a==static_cast<int>(i);
        const int j=first?e.b:e.a,p=first?e.pa:e.pb,q=first?e.pb:e.pa;
        next[i][p]=std::max(next[i][p],out.nodes[j].quality+.8*messages[j][1-q]-.25*e.cost);
      }
    }
    messages.swap(next);
  }
  std::vector<int> order(out.edges.size());std::iota(order.begin(),order.end(),0);
  const auto score=[&](int i){const auto& e=out.edges[i];return e.cost-.2*(messages[e.a][1-e.pa]+messages[e.b][1-e.pb]);};
  std::sort(order.begin(),order.end(),[&](int a,int b){return score(a)!=score(b)?score(a)<score(b):a<b;});
  std::vector<std::array<int,2>> links(out.nodes.size(),{-1,-1});
  std::vector<int> group(out.nodes.size());std::iota(group.begin(),group.end(),0);
  const auto leader=[&](int a){while(group[a]!=a)a=group[a];return a;};
  std::vector<std::set<int>> sections(out.nodes.size());
  for(std::size_t i=0;i<out.nodes.size();++i)for(int ob:out.observations[i])sections[i].insert(observations[ob].section);
  for(int ei:order) {
    auto& e=out.edges[ei];
    if(e.reason=="normal_filtered_barrier")continue;
    if(links[e.a][e.pa]>=0||links[e.b][e.pb]>=0){e.reason="port_occupied";continue;}
    int a=leader(e.a),b=leader(e.b);bool overlap=false;
    if(a!=b)for(int s:sections[a])if(sections[b].count(s)){overlap=true;break;}
    if(overlap){e.reason="same_section_conflict";continue;}
    if(!surface.corridor(out.nodes[e.a],out.nodes[e.b],mesh_scale)){e.reason="no_local_mesh_corridor";continue;}
    e.selected=true;e.reason="linked";links[e.a][e.pa]=ei;links[e.b][e.pb]=ei;
    if(a!=b) {if(sections[a].size()<sections[b].size())std::swap(a,b);group[b]=a;sections[a].insert(sections[b].begin(),sections[b].end());}
  }
  std::vector<bool> seen(out.nodes.size());
  const auto walk=[&](int start) {
    Track track;int node=start,previous=-1;
    while(!seen[node]) {
      seen[node]=true;track.nodes.push_back(node);int edge=-1;
      for(int ei:links[node])if(ei>=0&&ei!=previous){edge=ei;break;}
      if(edge<0)break;
      const auto& e=out.edges[edge];const int next=e.a==node?e.b:e.a;
      if(seen[next]&&next!=start)break;
      track.edges.push_back(edge);track.length+=e.distance;
      if(next==start){track.closed=true;break;}
      previous=edge;node=next;
    }
    out.tracks.push_back(std::move(track));
  };
  for(std::size_t i=0;i<out.nodes.size();++i)if(!seen[i]&&(links[i][0]<0||links[i][1]<0))walk(i);
  for(std::size_t i=0;i<out.nodes.size();++i)if(!seen[i])walk(i);
  return out;
}
}  // namespace tpp::continuity
