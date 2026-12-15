// On-contour feature extraction and global, topology-constrained feature association.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
  Vec sr_a=Vec::Zero(),sr_b=Vec::Zero();   // SR-fitted, sign-free normal axes of both flanks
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
  // Contour arc of the feature node and of its detected interval. A section is cut for ONE seam,
  // the one through its SR center; a valley elsewhere on the same contour belongs to another seam,
  // seen through a plane that is not perpendicular to it, and is not this section's weld point.
  double arc=0,arc_lo=0,arc_hi=0;
  bool own=true;
  // SR weld point: the two fitted flank lines meet at sr_corner; point is that corner moved onto
  // the real mesh contour along the seam normal, by snap_distance (signed, along the normal).
  Vec sr_corner=Vec::Zero();
  double snap_distance=0;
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
inline int alongTrackVote(std::vector<Feature>& features,double /*radius*/=0,int window=2) {
  // Every section of the same band and SR curve within the window votes, including those whose
  // own test failed (no corner, normals not matching the mesh, convex): a lone forward station
  // among rejected neighbours is noise, not a seam.
  std::map<std::tuple<int,int,int>,int> at;
  for(std::size_t i=0;i<features.size();++i)if(features[i].own)
    at.emplace(std::make_tuple(features[i].band,features[i].curve,features[i].station),static_cast<int>(i));
  int dropped=0;
  for(auto& f:features) {
    f.vote_support=f.vote_total=0;
    if(!f.own||!retainedByNormals(f))continue;
    for(int offset=-window;offset<=window;++offset) {
      const auto found=at.find(std::make_tuple(f.band,f.curve,f.station+offset));
      if(found==at.end())continue;
      ++f.vote_total;f.vote_support+=retainedByNormals(features[found->second]);
    }
    if(2*f.vote_support<f.vote_total)++dropped;
  }
  return dropped;
}
// Outward seam normal: bisector of both outward flank normals in the section plane. It leaves
// the groove where a torch enters it, so the torch axis points along -normal.
inline Vec seamNormal(const Feature& f) {
  const Vec v=f.rays.left_normal+f.rays.right_normal;
  return v.norm()>1e-12?Vec(v.normalized()):Vec::Zero();
}
struct WeldFrame {Vec tangent=Vec::Zero(),normal=Vec::Zero(),binormal=Vec::Zero();};
struct WeldPath {
  std::vector<int> points;          // indices into the kept features, in travel order
  std::vector<WeldFrame> frames;    // one right-handed frame per point: binormal = tangent x normal
  bool closed=false;
  double length=0;
};
struct WeldPathOptions {
  double link_radius=0;      // largest gap bridged inside a curve or between two pieces
  double duplicate_radius=0; // a point this close to an accepted, aligned point is the same seam
  double smoothing=0;        // Gaussian sigma (arc length) of the frame directions; 0 = none
  int max_station_gap=3;     // missing stations bridged inside one SR curve
  double max_normal_turn_deg=45; // seam normals further apart are different welds (e.g. at a corner)
  double min_length=0;       // shorter paths (arc length) are dropped: no weld is that short
};
// Ordered weld paths with orientation frames.
// 1. Each SR curve orders its points by station: the SR fit already knows the seam's order, so
//    neighbours are never guessed from 3D proximity, which zig-zags between nearby traces.
// 2. Bands overlap, so two curves can trace the same seam. Longer pieces are kept; points of
//    shorter pieces that repeat an accepted, aligned point are dropped.
// 3. Pieces are joined end to end, shortest gap first, only when the gap continues both pieces'
//    travel directions and the seam normals agree. A piece whose ends meet that way is closed.
// 4. Directions: tangent from the SR section axis, signed along travel; normal from the seam
//    bisector. Both are smoothed along the path, then made orthonormal.
inline std::vector<WeldPath> buildWeldPaths(const std::vector<Feature>& kept,const WeldPathOptions& options,
                                            std::size_t* short_points_dropped=nullptr) {
  std::vector<WeldPath> paths;if(kept.empty())return paths;
  const double cos_turn=std::cos(45*M_PI/180),cos_same=std::cos(30*M_PI/180);
  const double cos_normal=std::cos(options.max_normal_turn_deg*M_PI/180);
  std::vector<Vec> normal(kept.size());
  for(std::size_t i=0;i<kept.size();++i)normal[i]=seamNormal(kept[i]);
  // 1. Runs along each curve.
  std::map<int,std::vector<int>> by_curve;
  for(std::size_t i=0;i<kept.size();++i)by_curve[kept[i].curve].push_back(static_cast<int>(i));
  std::vector<std::vector<int>> runs;
  for(auto& [curve,ids]:by_curve) {
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return kept[a].station<kept[b].station;});
    std::vector<int> run;
    for(int id:ids) {
      if(!run.empty()) {
        const auto& last=kept[run.back()];
        if(kept[id].station-last.station>options.max_station_gap||
           (kept[id].point-last.point).norm()>options.link_radius||normal[id].dot(normal[run.back()])<cos_normal) {
          runs.push_back(std::move(run));run.clear();
        }
      }
      run.push_back(id);
    }
    if(!run.empty())runs.push_back(std::move(run));
  }
  // Travel direction of a point inside a run: its SR axis, signed by the neighbouring points.
  const auto signedAxis=[&](const std::vector<int>& run,std::size_t k) {
    Vec chord=Vec::Zero();
    if(k+1<run.size())chord+=kept[run[k+1]].point-kept[run[k]].point;
    if(k>0)chord+=kept[run[k]].point-kept[run[k-1]].point;
    const Vec axis=kept[run[k]].axis;
    return Vec(chord.dot(axis)<0?-axis:axis);
  };
  // 2. Remove repeated traces of an accepted seam (spatial hash of accepted points).
  std::stable_sort(runs.begin(),runs.end(),[](const auto& a,const auto& b){return a.size()>b.size();});
  const double cell=std::max(options.duplicate_radius,1e-9);
  std::map<std::array<long long,3>,std::vector<std::pair<int,Vec>>> accepted;
  const auto key=[&](const Vec& p){return std::array<long long,3>{
      static_cast<long long>(std::floor(p.x()/cell)),static_cast<long long>(std::floor(p.y()/cell)),
      static_cast<long long>(std::floor(p.z()/cell))};};
  std::vector<std::vector<int>> pieces;
  for(const auto& run:runs) {
    std::vector<bool> repeated(run.size(),false);
    for(std::size_t k=0;k<run.size();++k) {
      const int id=run[k];const Vec t=signedAxis(run,k);const auto c=key(kept[id].point);
      for(long long dx=-1;dx<=1&&!repeated[k];++dx)for(long long dy=-1;dy<=1&&!repeated[k];++dy)
        for(long long dz=-1;dz<=1&&!repeated[k];++dz) {
          const auto found=accepted.find({c[0]+dx,c[1]+dy,c[2]+dz});if(found==accepted.end())continue;
          for(const auto& [other,other_t]:found->second)
            if(kept[other].curve!=kept[id].curve&&(kept[other].point-kept[id].point).norm()<=options.duplicate_radius&&
               std::abs(other_t.dot(t))>=cos_same&&normal[other].dot(normal[id])>=cos_normal) {repeated[k]=true;break;}
        }
    }
    std::vector<int> piece;
    for(std::size_t k=0;k<=run.size();++k) {
      if(k<run.size()&&!repeated[k]) {piece.push_back(run[k]);continue;}
      if(piece.empty())continue;
      for(std::size_t j=0;j<piece.size();++j)accepted[key(kept[piece[j]].point)].push_back({piece[j],signedAxis(piece,j)});
      pieces.push_back(std::move(piece));piece.clear();
    }
  }
  // 3. Join pieces end to end. An end's outward direction points away from its piece.
  struct End {Vec point,out,normal;};
  const auto endOf=[&](const std::vector<int>& piece,bool tail) {
    const std::size_t k=tail?piece.size()-1:0;Vec t=signedAxis(piece,k);
    if(piece.size()==1)t=kept[piece[0]].axis;  // a single point may leave either way
    return End{kept[piece[k]].point,tail?t:Vec(-t),normal[piece[k]]};
  };
  const auto continues=[&](const End& a,const End& b,bool single_a,bool single_b) {
    // a's outward direction leads to b, and b's outward direction leads back to a.
    const Vec chord=b.point-a.point;const double length=chord.norm();
    if(length>options.link_radius||a.normal.dot(b.normal)<cos_normal)return false;
    if(length<1e-12)return true;
    const Vec d=chord/length;
    const double da=single_a?std::abs(a.out.dot(d)):a.out.dot(d),db=single_b?std::abs(b.out.dot(d)):-b.out.dot(d);
    return da>=cos_turn&&db>=cos_turn;
  };
  std::vector<bool> alive(pieces.size(),true);
  for(;;) {
    double best=std::numeric_limits<double>::infinity();int bi=-1,bj=-1;bool btail_i=false,btail_j=false;
    for(std::size_t i=0;i<pieces.size();++i)if(alive[i])for(std::size_t j=i+1;j<pieces.size();++j)if(alive[j])
      for(bool ti:{false,true})for(bool tj:{false,true}) {
        const End a=endOf(pieces[i],ti),b=endOf(pieces[j],tj);
        if(!continues(a,b,pieces[i].size()==1,pieces[j].size()==1))continue;
        const double d=(a.point-b.point).norm();
        if(d<best) {best=d;bi=static_cast<int>(i);bj=static_cast<int>(j);btail_i=ti;btail_j=tj;}
      }
    if(bi<0)break;
    auto& a=pieces[bi];auto b=std::move(pieces[bj]);alive[bj]=false;
    if(!btail_i)std::reverse(a.begin(),a.end());  // join at a's tail
    if(btail_j)std::reverse(b.begin(),b.end());   // ... to b's head
    a.insert(a.end(),b.begin(),b.end());
  }
  for(std::size_t i=0;i<pieces.size();++i)if(alive[i]) {
    WeldPath path;path.points=std::move(pieces[i]);
    if(path.points.size()>=5) {
      const End head=endOf(path.points,false),tail=endOf(path.points,true);
      path.closed=continues(tail,head,false,false);
    }
    paths.push_back(std::move(path));
  }
  // 4. Frames.
  for(auto& path:paths) {
    const auto& ids=path.points;const std::size_t n=ids.size();
    std::vector<double> s(n,0);
    for(std::size_t k=1;k<n;++k)s[k]=s[k-1]+(kept[ids[k]].point-kept[ids[k-1]].point).norm();
    path.length=n?s.back():0;
    const double period=path.closed?path.length+(kept[ids.front()].point-kept[ids.back()].point).norm():0;
    if(path.closed)path.length=period;
    std::vector<Vec> tangent(n),raw_normal(n);
    for(std::size_t k=0;k<n;++k) {
      Vec chord=Vec::Zero();
      const auto at=[&](std::ptrdiff_t j){return kept[ids[(j%static_cast<std::ptrdiff_t>(n)+n)%n]].point;};
      if(path.closed||k+1<n)chord+=at(k+1)-at(k);
      if(path.closed||k>0)chord+=at(k)-at(static_cast<std::ptrdiff_t>(k)-1);
      const Vec axis=kept[ids[k]].axis;
      tangent[k]=chord.norm()>1e-12?Vec(chord.dot(axis)<0?-axis:axis):axis;
      raw_normal[k]=normal[ids[k]];
    }
    const auto smooth=[&](const std::vector<Vec>& v) {
      if(!(options.smoothing>0))return v;
      std::vector<Vec> out(n,Vec::Zero());
      const double reach=3*options.smoothing;
      for(std::size_t k=0;k<n;++k) {
        for(std::size_t j=0;j<n;++j) {
          double d=std::abs(s[j]-s[k]);if(path.closed)d=std::min(d,period-d);
          if(d>reach)continue;
          out[k]+=std::exp(-.5*d*d/(options.smoothing*options.smoothing))*v[j];
        }
        out[k]=out[k].norm()>1e-12?Vec(out[k].normalized()):v[k];
      }
      return out;
    };
    tangent=smooth(tangent);raw_normal=smooth(raw_normal);
    path.frames.resize(n);
    for(std::size_t k=0;k<n;++k) {
      auto& f=path.frames[k];f.tangent=tangent[k];
      Vec m=raw_normal[k]-f.tangent*f.tangent.dot(raw_normal[k]);
      if(m.norm()<1e-9)m=f.tangent.unitOrthogonal();
      f.normal=m.normalized();f.binormal=f.tangent.cross(f.normal);
    }
  }
  // 5. A piece shorter than min_length is a fragment of noise or of a seam the fit lost.
  if(short_points_dropped)*short_points_dropped=0;
  paths.erase(std::remove_if(paths.begin(),paths.end(),[&](const WeldPath& p) {
    const bool too_short=p.length<options.min_length;
    if(too_short&&short_points_dropped)*short_points_dropped+=p.points.size();
    return too_short;
  }),paths.end());
  std::stable_sort(paths.begin(),paths.end(),[](const WeldPath& a,const WeldPath& b){return a.points.size()>b.points.size();});
  return paths;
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
    f.arc=s.arc[node];f.arc_lo=s.arc[lo];f.arc_hi=s.arc[hi];
    f.rays=normalIntersection(s,s.arc[lo],s.arc[hi],scale);
    if(f.rays.valid&&f.rays.forward)f.kind=1;
    else if(f.rays.valid&&f.rays.left_distance<0&&f.rays.right_distance<0)f.kind=-1;
    result.push_back(f);
  }
  // The section's own seam: the feature whose interval, widened by the measuring scale, contains
  // the contour point nearest the SR center; the nearest such feature when several do.
  double origin_arc=0,origin_distance=std::numeric_limits<double>::infinity();
  for(std::size_t i=0;i+1<s.points.size();++i) {
    const Vec d=s.points[i+1]-s.points[i];const double length=d.norm();
    const double t=length>1e-20?std::clamp((s.origin-s.points[i]).dot(d)/(length*length),0.,1.):0.;
    const double distance=(s.points[i]+t*d-s.origin).norm();
    if(distance<origin_distance) {origin_distance=distance;origin_arc=s.arc[i]+t*length;}
  }
  int own=-1;
  for(std::size_t i=0;i<result.size();++i) {
    const auto& f=result[i];
    if(origin_arc<f.arc_lo-scale||origin_arc>f.arc_hi+scale)continue;
    if(own<0||std::abs(f.arc-origin_arc)<std::abs(result[own].arc-origin_arc))own=static_cast<int>(i);
  }
  for(std::size_t i=0;i<result.size();++i)result[i].own=static_cast<int>(i)==own;
  return result;
}

// Weld point and normals from the SR fit, placed on the real mesh.
// 1. Orientation: the fit gives sign-free normal axes for the two sides. Each is matched to the
//    side of the section contour whose mesh normals it explains, and takes their outward sign.
// 2. Flank lines: on each side, the contour segments within [h, 4h] of the SR centre whose mesh
//    normal lies within 15 degrees of the fitted normal define the flank; its offset along the
//    fitted normal is their length-weighted median. Using the fitted direction instead of noisy
//    local normals makes the flank straight by construction.
// 3. Corner: the two flank lines meet in the section plane. For a sharp groove this is on the
//    mesh; for a filleted or chamfered groove it lies behind the transition surface.
// 4. Snap: the corner is moved along the seam normal (bisector of both fitted normals) to its
//    nearest crossing with the section contour within 4h of the SR centre: an observed mesh point
//    with its source triangle. Without a crossing the nearest contour point is used.
// The rays used for the valley test start on the contour at the [h, 2h] windows, as before, but
// point along the fitted normals.
// Two flanks whose fitted normals differ by less than this are one surface, not a seam.
constexpr double kMinCornerAngleDeg=25;
inline Feature srFeature(Section s,double scale) {
  Feature f;f.section=s.id;f.band=s.band;f.curve=s.curve;f.station=s.station;f.axis=s.axis;f.own=true;
  f.rays.reason="sr_normals_missing";
  if(s.points.size()<3||s.faces.size()+1!=s.points.size()||s.normals.size()!=s.faces.size()||
     s.sr_a.norm()<.5||s.sr_b.norm()<.5||!(scale>0))return f;
  s.arc.assign(s.points.size(),0);
  for(std::size_t i=1;i<s.points.size();++i)s.arc[i]=s.arc[i-1]+(s.points[i]-s.points[i-1]).norm();
  const Vec axis=s.axis.normalized();
  const auto inPlane=[&](Vec v){v-=axis*axis.dot(v);return v.norm()>1e-9?Vec(v.normalized()):Vec(Vec::Zero());};
  double origin_arc=0,best=std::numeric_limits<double>::infinity();
  for(std::size_t i=0;i+1<s.points.size();++i) {
    const Vec d=s.points[i+1]-s.points[i];const double l=d.norm();
    const double t=l>1e-20?std::clamp((s.origin-s.points[i]).dot(d)/(l*l),0.,1.):0.;
    const double dist=(s.points[i]+t*d-s.origin).norm();
    if(dist<best) {best=dist;origin_arc=s.arc[i]+t*l;}
  }
  f.arc=f.arc_lo=f.arc_hi=origin_arc;
  // Length-weighted mesh normal of the contour within an arc interval.
  const auto meshNormal=[&](double lo,double hi) {
    Vec n=Vec::Zero();
    for(std::size_t j=0;j<s.faces.size();++j)
      n+=std::max(0.,std::min(s.arc[j+1],hi)-std::max(s.arc[j],lo))*s.normals[j];
    return inPlane(n);
  };
  const double h=scale;
  if(origin_arc-2*h<0||origin_arc+2*h>s.arc.back()) {f.rays.reason="insufficient_flank_support";return f;}
  const Vec mL=meshNormal(origin_arc-2*h,origin_arc-h),mR=meshNormal(origin_arc+h,origin_arc+2*h);
  Vec a=inPlane(s.sr_a),b=inPlane(s.sr_b);
  if(mL.norm()<.5||mR.norm()<.5||a.norm()<.5||b.norm()<.5) {f.rays.reason="unresolved_outside_normals";return f;}
  if(std::abs(a.dot(mL))+std::abs(b.dot(mR))<std::abs(a.dot(mR))+std::abs(b.dot(mL)))std::swap(a,b);
  const Vec nL=a.dot(mL)<0?Vec(-a):a,nR=b.dot(mR)<0?Vec(-b):b;
  const double cos_match=std::cos(45*M_PI/180);
  if(nL.dot(mL)<cos_match||nR.dot(mR)<cos_match) {f.rays.reason="sr_normals_do_not_match_mesh";return f;}
  f.rays=intersectNormalRays(at(s,origin_arc-1.5*h),nL,at(s,origin_arc+1.5*h),nR,axis,scale);
  if(f.rays.valid&&f.rays.forward)f.kind=1;else if(f.rays.valid&&f.rays.left_distance<0&&f.rays.right_distance<0)f.kind=-1;
  f.angle=std::acos(std::clamp(nL.dot(nR),-1.,1.));f.wide_angle=f.angle;f.quality=1;
  if(f.angle<kMinCornerAngleDeg*M_PI/180) {   // nearly one plane: no seam, only noise decides
    f.kind=0;f.rays.valid=false;f.rays.reason="flank_normals_nearly_parallel";return f;
  }
  // Flank offsets along the fitted normals.
  const double cos_flank=std::cos(15*M_PI/180);
  const auto offset=[&](const Vec& n,double lo,double hi,double& value) {
    std::vector<std::pair<double,double>> samples;double total=0;
    for(int pass=0;pass<2&&samples.empty();++pass)
      for(std::size_t j=0;j<s.faces.size();++j) {
        const double w=std::max(0.,std::min(s.arc[j+1],hi)-std::max(s.arc[j],lo));
        if(w<=0||(pass==0&&inPlane(s.normals[j]).dot(n)<cos_flank))continue;
        samples.push_back({n.dot(.5*(s.points[j]+s.points[j+1])),w});
      }
    if(samples.empty())return false;
    std::sort(samples.begin(),samples.end());
    for(const auto& x:samples)total+=x.second;
    double run=0;for(const auto& x:samples) {run+=x.second;if(run>=total/2) {value=x.first;break;}}
    return true;
  };
  double dL=0,dR=0;
  if(!offset(nL,std::max(0.,origin_arc-4*h),origin_arc-h,dL)||!offset(nR,origin_arc+h,std::min(s.arc.back(),origin_arc+4*h),dR)) {
    f.rays.valid=false;f.rays.reason="insufficient_flank_support";return f;
  }
  Eigen::Matrix3d m;m.row(0)=nL.transpose();m.row(1)=nR.transpose();m.row(2)=axis.transpose();
  if(std::abs(m.determinant())<1e-8) {f.rays.valid=false;f.rays.reason="parallel_or_antiparallel_normals";return f;}
  f.sr_corner=m.inverse()*Vec(dL,dR,axis.dot(s.origin));
  const Vec bisector=inPlane(nL+nR),side=axis.cross(bisector);
  int segment=-1;double best_t=std::numeric_limits<double>::infinity(),best_u=0;
  for(std::size_t j=0;j+1<s.points.size();++j) {
    if(s.arc[j+1]<origin_arc-4*h||s.arc[j]>origin_arc+4*h)continue;
    const double u0=side.dot(s.points[j]-f.sr_corner),u1=side.dot(s.points[j+1]-f.sr_corner);
    if((u0>0&&u1>0)||(u0<0&&u1<0)||u0==u1)continue;
    const double u=u0/(u0-u1);
    const double t=bisector.dot(s.points[j]+u*(s.points[j+1]-s.points[j])-f.sr_corner);
    if(std::abs(t)<std::abs(best_t)) {best_t=t;segment=static_cast<int>(j);best_u=u;}
  }
  if(segment<0) {  // no crossing: nearest contour point in the window
    double nearest=std::numeric_limits<double>::infinity();
    for(std::size_t j=0;j+1<s.points.size();++j) {
      if(s.arc[j+1]<origin_arc-4*h||s.arc[j]>origin_arc+4*h)continue;
      const Vec d=s.points[j+1]-s.points[j];const double l2=d.squaredNorm();
      const double u=l2>1e-24?std::clamp((f.sr_corner-s.points[j]).dot(d)/l2,0.,1.):0.;
      const double dist=(s.points[j]+u*d-f.sr_corner).norm();
      if(dist<nearest) {nearest=dist;segment=static_cast<int>(j);best_u=u;}
    }
  }
  if(segment<0) {f.rays.valid=false;f.rays.reason="sr_corner_not_on_contour";return f;}
  f.node=segment;f.face=s.faces[segment];
  f.point=s.points[segment]+best_u*(s.points[segment+1]-s.points[segment]);
  f.snap_distance=bisector.dot(f.point-f.sr_corner);
  f.arc=s.arc[segment]+best_u*(s.arc[segment+1]-s.arc[segment]);
  f.arc_lo=std::min(f.arc,origin_arc);f.arc_hi=std::max(f.arc,origin_arc);f.width=f.arc_hi-f.arc_lo;
  return f;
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
