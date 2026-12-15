#include <functional>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include "weld_continuity.hpp"
namespace wc=tpp::continuity;
void require(bool value,const char* text){if(!value)throw std::runtime_error(text);}

void observedFeatures() {
  wc::Section s;s.axis=wc::Vec::UnitY();
  for(int i=-10;i<=10;++i)s.points.emplace_back(i*.0005,0,.6*std::abs(i*.0005));
  for(std::size_t i=1;i<s.points.size();++i) {
    s.faces.push_back(i-1);wc::Vec n(i<=10?.6:-.6,0,1);s.normals.push_back(n.normalized());
  }
  auto candidates=wc::features(s,.0012);
  require(candidates.size()==1&&candidates[0].kind==1,"A V groove must have one valley feature");
  require(candidates[0].point.norm()<1e-10,"The sharp tip must remain an observed contour vertex");
  for(auto& n:s.normals)n=-n;
  candidates=wc::features(s,.0012);
  require(candidates.size()==1&&candidates[0].kind==-1,"Original normal orientation must distinguish ridge from valley");
  for(auto& n:s.normals)n=-n;
  std::reverse(s.points.begin(),s.points.end());std::reverse(s.faces.begin(),s.faces.end());std::reverse(s.normals.begin(),s.normals.end());
  candidates=wc::features(s,.0012);
  require(candidates.size()==1&&candidates[0].kind==1&&candidates[0].point.norm()<1e-10,"Contour reversal must preserve the physical feature");
  for(auto& p:s.points)p.z()=0;
  require(wc::features(s,.0012).empty(),"A flat section must not invent a seam feature");
}

wc::Section wedge(double opening,bool ridge=false) {
  wc::Section s;s.axis=wc::Vec::UnitY();
  const double slope=std::tan((180-opening)*M_PI/360)*(ridge?-1:1);
  for(int i=-40;i<=40;++i) {
    const double x=i*.00025;s.points.emplace_back(x,0,slope*std::abs(x));
  }
  for(std::size_t i=1;i<s.points.size();++i) {
    s.faces.push_back(i-1);wc::Vec n(i<=40?slope:-slope,0,1);s.normals.push_back(n.normalized());
  }
  return s;
}
void normalRayFilter() {
  // Both 135 and 150 degrees now pass: this is convergence, not the old angle gate.
  for(double opening:{90.,120.,135.,150.}) {
    auto f=wc::features(wedge(opening),.0012);
    require(f.size()==1&&wc::retainedByNormals(f.front()),"Supported concave flanks must have a forward normal intersection");
    const auto& r=f.front().rays;
    require(r.left_distance>0&&r.right_distance>0&&r.residual<1e-12,"Both normals must reach the same point in their positive directions");
    require((r.left_origin+r.left_distance*r.left_normal-r.point).norm()<1e-12,"Intersection must lie on the left positioned ray");
    require((r.right_origin+r.right_distance*r.right_normal-r.point).norm()<1e-12,"Intersection must lie on the right positioned ray");
  }
  auto ridge=wc::features(wedge(90,true),.0012);
  require(ridge.size()==1&&ridge.front().rays.valid,"Ridge normal lines also have an intersection");
  require(ridge.front().rays.left_distance<0&&ridge.front().rays.right_distance<0,
          "The ridge intersection is behind both outward ray origins");
  require(!wc::retainedByNormals(ridge.front()),"Reverse extensions must never pass a forward ray filter");
  auto s=wedge(90);auto original=wc::features(s,.0012).front().rays;
  std::reverse(s.points.begin(),s.points.end());std::reverse(s.faces.begin(),s.faces.end());std::reverse(s.normals.begin(),s.normals.end());
  s.axis=-s.axis;
  const Eigen::Matrix3d rotation=Eigen::AngleAxisd(.8,wc::Vec(1,2,3).normalized()).toRotationMatrix();
  const wc::Vec offset(.8,-.1,.4);
  for(auto& p:s.points)p=rotation*p+offset;
  for(auto& n:s.normals)n=rotation*n;
  s.axis=rotation*s.axis;
  auto f=wc::features(s,.0012);
  require(f.size()==1&&wc::retainedByNormals(f.front())&&(f.front().rays.point-rotation*original.point-offset).norm()<1e-10,
          "Positioned intersections must survive contour reversal, axis sign and rigid transforms");
  s=wedge(90);
  for(std::size_t i=40;i<s.normals.size();++i)s.normals[i]=-s.normals[i];
  f=wc::features(s,.0012);
  require(!f.empty()&&!wc::retainedByNormals(f.front()),"Intersection behind one of the two origins must be rejected");
}
void positionedRaysAndDegeneracies() {
  const wc::Vec left(-.002,0,0),right(.002,0,0),a(1,0,1),b(-1,0,1),axis=wc::Vec::UnitY();
  auto r=wc::intersectNormalRays(left,a,right,b,axis,.001);
  require(r.forward&&(r.point-wc::Vec(0,0,.002)).norm()<1e-12,"Converging outward rays must intersect above the two origins");
  r=wc::intersectNormalRays(right,a,left,b,axis,.001);
  require(r.valid&&!r.forward&&r.left_distance<0&&r.right_distance<0,
          "Identical normal directions with swapped surface origins diverge; directions alone are insufficient");
  r=wc::intersectNormalRays(left,a,right,-b,axis,.001);
  require(r.valid&&!r.forward&&r.left_distance*r.right_distance<0,"One backward extension is insufficient");
  r=wc::intersectNormalRays(left,axis,right,b,axis,.001);
  require(!r.valid&&!r.forward,"A normal parallel to the cutting axis has no in-plane direction");
  r=wc::intersectNormalRays(left,wc::Vec::UnitZ(),right,wc::Vec::UnitZ(),axis,.001);
  require(!r.valid&&!r.forward,"Parallel distinct rays have no unique intersection");
  r=wc::intersectNormalRays(left,wc::Vec::UnitX(),right,-wc::Vec::UnitX(),axis,.001);
  require(!r.valid&&!r.forward,"Collinear opposite rays do not define a stable unique intersection");
  r=wc::intersectNormalRays(left,wc::Vec(1e-10,0,1),right,wc::Vec(-1e-10,0,1),axis,.001);
  require(!r.valid&&!r.forward,"Numerically parallel rays must not produce a spurious distant intersection");
  r=wc::intersectNormalRays(left,a,right+wc::Vec(0,.001,0),b,axis,.001);
  require(!r.valid&&!r.forward,"Skew rays must not pass merely because their 2D projections cross");
}
void intersectionDistanceLimit() {
  for(const auto distances:std::vector<std::pair<double,double>>{{.099,.099},{.10,.10},{.101,.099},{.099,.101}}) {
    const auto [left,right]=distances;
    wc::Feature f;f.rays=wc::intersectNormalRays(wc::Vec::Zero(),wc::Vec::UnitX(),
        wc::Vec(left,0,-right),wc::Vec::UnitZ(),wc::Vec::UnitY(),.001);
    require(f.rays.valid&&f.rays.forward,"Distance-limited examples still have valid forward intersections");
    const bool expected=left<=.10&&right<=.10;
    require(wc::retainedByNormals(f)==expected,"Both ray lengths must be within 10 cm, including the boundary");
    require(expected||f.rays.reason=="normal_intersection_beyond_10cm","Excess distance on either side must record a rejection reason");
  }
}
void roundedOpening() {
  wc::Section s;s.axis=wc::Vec::UnitY();
  for(int i=0;i<30;++i)s.points.emplace_back(-.008+i*.0002,0,0);
  for(int i=0;i<=20;++i) {
    const double a=-M_PI/2+i*M_PI/40;
    s.points.emplace_back(-.002+.002*std::cos(a),0,.002+.002*std::sin(a));
  }
  for(int i=1;i<=30;++i)s.points.emplace_back(0,0,.002+i*.0002);
  for(std::size_t i=1;i<s.points.size();++i) {
    const wc::Vec d=(s.points[i]-s.points[i-1]).normalized();
    s.faces.push_back(i-1);s.normals.emplace_back(-d.z(),0,d.x());
  }
  auto f=wc::features(s,.0007);
  require(f.size()==1&&f.front().rounded,"A rounded shoulder must remain one transition feature");
  require(f.front().angle*180/M_PI<45,"The local rounded turn is intentionally too small to represent the full opening");
  require(wc::retainedByNormals(f.front()),
          "A rounded groove must be classified by normals on its outer flanks");
}

void flankWindowStartsAtH() {
  wc::Section s;s.axis=wc::Vec::UnitY();
  s.points={{-.004,0,0},{-.002,0,0},{-.001,0,0},{-.0005,0,.0002},{0,0,.0005},{.0003,0,.001}};
  const double h=(s.points[3]-s.points[2]).norm()+(s.points[4]-s.points[3]).norm();
  for(int i=1;i<=3;++i)s.points.emplace_back(.0003,0,.001+i*h);
  s.arc.assign(s.points.size(),0);
  for(std::size_t i=1;i<s.points.size();++i) {
    const wc::Vec d=(s.points[i]-s.points[i-1]).normalized();
    s.arc[i]=s.arc[i-1]+(s.points[i]-s.points[i-1]).norm();
    s.faces.push_back(i-1);s.normals.emplace_back(-d.z(),0,d.x());
  }
  const auto rays=wc::normalIntersection(s,s.arc[4],s.arc[5],h);
  require(rays.valid&&rays.forward&&(rays.left_normal-wc::Vec::UnitZ()).norm()<1e-12&&
          (rays.right_normal+wc::Vec::UnitX()).norm()<1e-12,
          "The curved inner 0..h region must not bias normals measured on h..2h flanks");
}

struct Ribbon {
  pcl::PointCloud<pcl::PointNormal> cloud;tpp::MeshTriangles triangles;
  std::vector<wc::Feature> features;
  static constexpr int width=11,rows=61;
  void add(double dz,int section_base=0) {
    int base=cloud.size(),face_base=triangles.size();
    for(int y=0;y<rows;++y)for(int x=0;x<width;++x) {
      pcl::PointNormal p;p.x=(x-5)*.001;p.y=y*.0006;p.z=.6*std::abs(p.x)+dz;
      p.normal_x=x<5?.6:-.6;p.normal_y=0;p.normal_z=1;cloud.push_back(p);
    }
    for(int y=0;y+1<rows;++y)for(int x=0;x+1<width;++x) {
      int a=base+y*width+x;triangles.push_back({a,a+1,a+width});triangles.push_back({a+1,a+width+1,a+width});
    }
    for(int row=0;row+1<rows;++row) {
      wc::Feature f;f.id=features.size();f.section=section_base+row;f.station=row;
      f.band=row<30?0:1;f.curve=f.band;f.point={0,(row+.5)*.0006,dz};f.axis=wc::Vec::UnitY();
      f.face=face_base+row*2*(width-1)+9;f.kind=1;f.angle=1;f.wide_angle=1.2;f.quality=.9;
      features.push_back(f);
    }
  }
};
void acrossBandsAndGaps() {
  Ribbon r;r.add(0);
  r.features.erase(r.features.begin()+12,r.features.begin()+15);
  wc::Surface surface(r.cloud,r.triangles);
  const auto result=wc::assemble(r.features,surface,.0006,.0005);
  require(result.tracks.size()==1,"A persistent feature must continue across band IDs and a short sampled gap");
  require(result.tracks[0].nodes.size()==r.features.size(),"All measured sections must retain membership");
  bool cross=false,gap=false;
  for(const auto& e:result.edges)if(e.selected) {
    cross|=result.nodes[e.a].band!=result.nodes[e.b].band;gap|=e.inferred;
    std::vector<wc::SurfaceSegment> path;
    require(surface.corridor(result.nodes[e.a],result.nodes[e.b],.0005,&path),"Selected edges need a mesh corridor");
    for(const auto& segment:path) {
      tpp::validateSourcePoint(segment.a,segment.face,r.cloud,r.triangles);
      tpp::validateSourcePoint(segment.b,segment.face,r.cloud,r.triangles);
    }
  }
  require(cross&&gap,"Cross-band links and inferred gap links must be explicit");
}
void filteredSectionsAreBarriers() {
  Ribbon r;r.add(0);
  r.features.erase(r.features.begin()+12,r.features.begin()+15);
  wc::Surface surface(r.cloud,r.triangles);
  const auto result=wc::assemble(r.features,surface,.0006,.0005,{{0,12},{0,13},{0,14}});
  require(result.tracks.size()==2,"Tracking must not reconnect across sections explicitly rejected by the normal-ray filter");
  bool recorded=false;
  for(const auto& e:result.edges)if(e.reason=="normal_filtered_barrier") {
    recorded=true;require(!e.selected,"Normal-ray-barrier associations must remain unselected");
  }
  require(recorded,"Rejected gap associations must record the normal-ray barrier");
}
void rejectedCornerIsLocalBarrier() {
  Ribbon r;r.add(0);
  auto rejected=r.features[13];rejected.rays.reason="reverse_normal_intersection";
  r.features.erase(r.features.begin()+12,r.features.begin()+15);
  wc::Surface surface(r.cloud,r.triangles);
  auto result=wc::assemble(r.features,surface,.0006,.0005,{}, {rejected});
  require(result.tracks.size()==2,"An excluded corner must block gap filling even when its section has other retained corners");
  rejected.point+=wc::Vec(.004,0,.0024);
  result=wc::assemble(r.features,surface,.0006,.0005,{}, {rejected});
  require(result.tracks.size()==1,"A different rejected corner elsewhere on the same section must not block this weld");
}
void nearbySheets(bool connected) {
  Ribbon r;r.add(0,0);r.add(.00001,1000);
  if(connected) {
    int a=(Ribbon::rows-1)*Ribbon::width,b=Ribbon::rows*Ribbon::width+a;
    for(int x=0;x+1<Ribbon::width;++x) {
      r.triangles.push_back({a+x,a+x+1,b+x});r.triangles.push_back({a+x+1,b+x+1,b+x});
    }
    r.features.erase(std::remove_if(r.features.begin(),r.features.end(),[](const auto& f){return f.station>40;}),r.features.end());
  }
  wc::Surface surface(r.cloud,r.triangles);const auto result=wc::assemble(r.features,surface,.0006,.0005);
  require(result.tracks.size()==2,"Nearby independent feature tracks must stay separate");
  for(const auto& e:result.edges)if(e.selected)
    require((result.nodes[e.a].section<1000)==(result.nodes[e.b].section<1000),
            "Nearby sheets connected outside the local corridor must not be joined");
}
void periodicTrack() {
  pcl::PointCloud<pcl::PointNormal> cloud;tpp::MeshTriangles triangles;std::vector<wc::Feature> features;
  constexpr int n=48;
  for(int i=0;i<n;++i)for(double r:{.004,.006}) {
    const double angle=2*M_PI*i/n;pcl::PointNormal p;
    p.x=r*std::cos(angle);p.y=r*std::sin(angle);p.z=0;cloud.push_back(p);
  }
  for(int i=0;i<n;++i) {
    const int j=(i+1)%n;triangles.push_back({2*i,2*i+1,2*j});triangles.push_back({2*i+1,2*j+1,2*j});
    const double a=2*M_PI*i/n;wc::Feature f;f.id=i;f.section=i;f.station=i;f.face=2*i;f.band=i<n/2?0:1;
    f.point={.005*std::cos(a),.005*std::sin(a),0};f.axis={-std::sin(a),std::cos(a),0};
    if(i>=n/2)f.axis=-f.axis;
    f.kind=1;f.angle=1;f.wide_angle=1.2;f.quality=.9;features.push_back(f);
  }
  wc::Surface surface(cloud,triangles);const auto result=wc::assemble(features,surface,.00065,.0005);
  require(result.tracks.size()==1&&result.tracks[0].closed,"A complete ring must survive the artificial origin and tangent sign flips");
  require(result.tracks[0].nodes.size()==n&&result.tracks[0].edges.size()==n,"A loop must contain each feature and its closure exactly once");
  features.erase(features.begin()+12);
  const auto broken=wc::assemble(features,surface,.00065,.0005,{{0,12}});
  require(broken.tracks.size()==1&&!broken.tracks[0].closed&&broken.tracks[0].nodes.size()==n-1,
          "An normal-rejected station must open the loop without also breaking its artificial origin");
}
void alongTrackVoteKeepsPersistentFeatures() {
  const auto forward=wc::intersectNormalRays(wc::Vec(-.002,0,0),wc::Vec(1,0,1),wc::Vec(.002,0,0),wc::Vec(-1,0,1),wc::Vec::UnitY(),.001);
  const auto reverse=wc::intersectNormalRays(wc::Vec(-.002,0,0),wc::Vec(-1,0,1),wc::Vec(.002,0,0),wc::Vec(1,0,1),wc::Vec::UnitY(),.001);
  require(forward.forward&&reverse.valid&&!reverse.forward,"Vote fixtures need forward and reverse examples");
  const auto row=[&](int station,bool kept,int curve=0) {
    wc::Feature f;f.station=station;f.curve=curve;f.section=station;f.point={0,station*.0006,0};
    f.rays=kept?forward:reverse;return f;
  };
  std::vector<wc::Feature> features;
  for(int station=0;station<7;++station)features.push_back(row(station,station!=3));
  wc::alongTrackVote(features,.004);
  for(const auto& f:features) {
    const int total=1+std::min(f.station,2)+std::min(6-f.station,2);   // both ends see fewer stations
    if(f.station!=3)require(f.vote_total==total&&f.vote_support==total-(std::abs(f.station-3)<=2?1:0),
        "Each station votes with itself and its four nearest neighbours");
    require(f.station==3||2*f.vote_support>=f.vote_total,"A persistent groove must survive one disagreeing station");
  }
  features={row(0,false),row(1,false),row(2,true),row(3,false),row(4,false)};
  features.push_back(row(2,true,7));   // another curve at the same place never votes
  const int dropped=wc::alongTrackVote(features,.004);
  require(dropped==1&&features[2].vote_support==1&&features[2].vote_total==5,"A lone forward station among rejected neighbours must be dropped");
  require(features[5].vote_support==1&&features[5].vote_total==1,"Without matched neighbours a section keeps its own decision");
}
void weldPathsFollowSeams() {
  const auto groove=wc::intersectNormalRays(wc::Vec(-.002,0,0),wc::Vec(1,0,1),wc::Vec(.002,0,0),wc::Vec(-1,0,1),wc::Vec::UnitY(),.001);
  const auto point=[&](int curve,int station,wc::Vec xyz,wc::Vec axis) {
    wc::Feature f;f.curve=curve;f.station=station;f.section=curve*1000+station;f.point=xyz;f.axis=axis.normalized();f.rays=groove;return f;
  };
  wc::WeldPathOptions options;options.link_radius=.0048;options.duplicate_radius=.0012;options.smoothing=.0012;
  const auto orthonormal=[&](const wc::WeldPath& p) {
    for(const auto& f:p.frames)
      if(std::abs(f.tangent.norm()-1)>1e-9||std::abs(f.normal.norm()-1)>1e-9||std::abs(f.tangent.dot(f.normal))>1e-9||
         (f.tangent.cross(f.normal)-f.binormal).norm()>1e-9)return false;
    return true;
  };
  // Stations out of order and with alternating axis signs: one path, in station order, one direction.
  std::vector<wc::Feature> kept;
  for(int i:{3,0,5,1,4,2})kept.push_back(point(0,i,{0,i*.0006,0},wc::Vec(0,i%2?-1.:1.,0)));
  auto paths=wc::buildWeldPaths(kept,options);
  require(paths.size()==1&&paths[0].points.size()==6&&!paths[0].closed&&orthonormal(paths[0]),"One curve must give one ordered path");
  for(std::size_t k=0;k+1<6;++k) {
    const auto& a=kept[paths[0].points[k]];const auto& b=kept[paths[0].points[k+1]];
    require(std::abs(a.station-b.station)==1,"Points must follow the SR station order");
    require((b.point-a.point).dot(paths[0].frames[k].tangent)>0,"The tangent must point along travel");
  }
  for(const auto& f:paths[0].frames)require((f.normal-wc::Vec::UnitZ()).norm()<1e-9,"The normal is the outward seam bisector");
  // A second, shorter curve repeating the same seam 0.2 mm away is not a second weld.
  for(int i=1;i<5;++i)kept.push_back(point(1,i,{.0002,i*.0006+.0003,0},wc::Vec::UnitY()));
  paths=wc::buildWeldPaths(kept,options);
  require(paths.size()==1&&paths[0].points.size()==6,"A repeated trace from an overlapping band must be dropped");
  // A continuing curve after a 2 mm gap is joined; a crossing seam at the same end is not.
  for(int i=0;i<4;++i)kept.push_back(point(2,i,{0,.005+i*.0006,0},-wc::Vec::UnitY()));
  for(int i=0;i<4;++i)kept.push_back(point(3,i,{.001+i*.0006,.0035,0},wc::Vec::UnitX()));
  paths=wc::buildWeldPaths(kept,options);
  require(paths.size()==2&&paths[0].points.size()==10&&paths[1].points.size()==4,"Aligned pieces join, crossing pieces stay apart");
  for(std::size_t k=0;k+1<paths[0].points.size();++k)
    require(kept[paths[0].points[k+1]].point.y()>kept[paths[0].points[k]].point.y(),"A joined path keeps one travel direction");
  // A ring on one curve is closed and its frames are continuous across the closure.
  kept.clear();
  for(int i=0;i<24;++i) {
    const double a=2*M_PI*i/24;
    kept.push_back(point(5,i,{.004*std::cos(a),.004*std::sin(a),0},{-std::sin(a),std::cos(a),0}));
  }
  paths=wc::buildWeldPaths(kept,options);
  require(paths.size()==1&&paths[0].closed&&paths[0].points.size()==24&&orthonormal(paths[0]),"A ring must be one closed path");
  // A nearby seam with the opposite normal is a different weld.
  auto other=point(9,0,{.0002,0,.0002},wc::Vec::UnitY());
  other.rays=wc::intersectNormalRays(wc::Vec(-.002,0,0),wc::Vec(-1,0,-1),wc::Vec(.002,0,0),wc::Vec(1,0,-1),wc::Vec::UnitY(),.001);
  kept={point(8,0,{0,0,0},wc::Vec::UnitY()),point(8,1,{0,.0006,0},wc::Vec::UnitY()),other};
  paths=wc::buildWeldPaths(kept,options);
  require(paths.size()==2,"Opposite seam normals must not be joined");
}
void sectionKeepsItsOwnSeam() {
  // Two V grooves on one contour; the section was cut for the one through its origin.
  wc::Section s;s.axis=wc::Vec::UnitY();
  const auto z=[](double x){return .6*std::min(std::abs(x),std::abs(x-.008));};
  for(int i=-16;i<=32;++i)s.points.emplace_back(i*.0005,0,z(i*.0005));
  for(std::size_t i=1;i<s.points.size();++i) {
    s.faces.push_back(i-1);const wc::Vec d=s.points[i]-s.points[i-1];s.normals.push_back(wc::Vec(-d.z(),0,d.x()).normalized());
  }
  for(double origin:{0.,.008}) {
    s.origin={origin,0,0};
    const auto found=wc::features(s,.0012);
    require(std::count_if(found.begin(),found.end(),[](const auto& f){return f.kind==1;})==2,"Both grooves are measured");
    int own=0;for(const auto& f:found)if(f.own) {++own;require(std::abs(f.point.x()-origin)<1e-9,"The own feature is the one at the section center");}
    require(own==1,"Exactly one feature belongs to the section's seam");
  }
  s.origin={.004,0,.0024};
  // Cut through the ridge between them: neither groove is this section's weld point.
  for(const auto& f:wc::features(s,.0012))require(!(f.own&&wc::retainedByNormals(f)),"A section centred on a ridge has no weld point");
}
// A section through z = f(x) in the plane y = 0, with outward normals pointing up into the air.
wc::Section profile(const std::function<double(double)>& z,double half,double step) {
  wc::Section s;s.axis=wc::Vec::UnitY();
  for(double x=-half;x<=half+1e-12;x+=step)s.points.emplace_back(x,0,z(x));
  for(std::size_t i=1;i<s.points.size();++i) {
    s.faces.push_back(i-1);const wc::Vec d=s.points[i]-s.points[i-1];s.normals.push_back(wc::Vec(-d.z(),0,d.x()).normalized());
  }
  return s;
}
void srWeldPointOnMesh() {
  const wc::Vec left=wc::Vec(1,0,1).normalized(),right=wc::Vec(-1,0,1).normalized();
  // Sharp 90 degree groove: the fitted flanks meet at the tip, which is on the mesh.
  auto s=profile([](double x){return std::abs(x);},.006,.0001);
  s.origin=wc::Vec::Zero();s.sr_a=-right;s.sr_b=left;   // sign-free and in either order
  auto f=wc::srFeature(s,.0012);
  require(f.rays.valid&&f.rays.forward&&f.kind==1,"A groove fitted by SR must pass the valley test");
  require(f.point.norm()<1e-9&&std::abs(f.snap_distance)<1e-9,"A sharp corner is its own mesh point");
  require((f.rays.left_normal-left).norm()<1e-9&&(f.rays.right_normal-right).norm()<1e-9,"Fitted normals take the outward mesh sign");
  require((wc::seamNormal(f)-wc::Vec::UnitZ()).norm()<1e-9,"The seam normal bisects both flanks");
  // Filleted groove of radius R: the corner is behind the fillet; the weld point is its middle.
  const double R=.002,tangent=R/std::sqrt(2.);
  s=profile([&](double x){return std::abs(x)<tangent?R*std::sqrt(2.)-std::sqrt(R*R-x*x):std::abs(x);},.008,.0001);
  s.origin={0,0,R*(std::sqrt(2.)-1)};s.sr_a=left;s.sr_b=right;
  f=wc::srFeature(s,.0012);
  require(f.rays.forward,"A filleted groove is a valley");
  require(f.sr_corner.norm()<2e-5,"The flank lines meet at the virtual sharp corner");
  require(std::abs(f.point.x())<1e-9&&std::abs(f.point.z()-R*(std::sqrt(2.)-1))<5e-6,"The snapped point is the fillet middle on the mesh");
  require(std::abs(f.snap_distance-R*(std::sqrt(2.)-1))<2e-5,"The snap moves outward from the corner to the surface");
  // A convex edge with matching fitted normals is not a groove.
  s=profile([](double x){return -std::abs(x);},.006,.0001);s.origin=wc::Vec::Zero();
  s.sr_a=wc::Vec(-1,0,1).normalized();s.sr_b=wc::Vec(1,0,1).normalized();
  f=wc::srFeature(s,.0012);
  require(f.rays.valid&&!f.rays.forward&&!wc::retainedByNormals(f),"A convex edge must not become a weld point");
  // A fit that does not describe this section is rejected rather than trusted.
  s=profile([](double x){return std::abs(x);},.006,.0001);s.origin=wc::Vec::Zero();
  s.sr_a=wc::Vec::UnitX();s.sr_b=wc::Vec::UnitX();
  f=wc::srFeature(s,.0012);
  require(f.rays.reason=="sr_normals_do_not_match_mesh"&&!wc::retainedByNormals(f),"Mismatched SR normals must be rejected");
  // A nearly flat, slightly concave surface (10 degrees between flanks) is no seam.
  const double k=std::tan(5*M_PI/180);
  s=profile([&](double x){return k*std::abs(x);},.006,.0001);s.origin=wc::Vec::Zero();
  s.sr_a=wc::Vec(k,0,1).normalized();s.sr_b=wc::Vec(-k,0,1).normalized();
  f=wc::srFeature(s,.0012);
  require(f.rays.reason=="flank_normals_nearly_parallel"&&!wc::retainedByNormals(f),"A nearly flat surface must not become a weld point");
}
void voteCountsRejectedSections() {
  const auto forward=wc::intersectNormalRays(wc::Vec(-.002,0,0),wc::Vec(1,0,1),wc::Vec(.002,0,0),wc::Vec(-1,0,1),wc::Vec::UnitY(),.001);
  std::vector<wc::Feature> features;
  for(int station=0;station<9;++station) {   // stations 3,4 pass; the rest failed before any ray test
    wc::Feature f;f.station=station;f.section=station;
    if(station==3||station==4)f.rays=forward;else f.rays.reason="sr_normals_do_not_match_mesh";
    features.push_back(f);
  }
  wc::alongTrackVote(features);
  require(features[3].vote_total==5&&features[3].vote_support==2&&features[4].vote_total==5,"Rejected sections vote too");
  // A long seam with a few failed stations still passes, and short paths are dropped.
  std::vector<wc::Feature> kept;
  for(int station=0;station<12;++station) {
    wc::Feature f;f.id=kept.size();f.station=station;f.section=station;f.curve=station<10?0:1;f.band=f.curve;
    f.point={0,station<10?station*.0006:.05+station*.0006,0};f.rays=forward;kept.push_back(f);
  }
  wc::WeldPathOptions options;options.link_radius=.004;options.duplicate_radius=.0003;options.min_length=.003;
  std::size_t dropped=0;const auto paths=wc::buildWeldPaths(kept,options,&dropped);
  require(paths.size()==1&&paths[0].points.size()==10&&dropped==2,"A two-point piece is dropped, the seam is kept");
}
int main()try {
 srWeldPointOnMesh();voteCountsRejectedSections();
 weldPathsFollowSeams();sectionKeepsItsOwnSeam();
 alongTrackVoteKeepsPersistentFeatures();observedFeatures();normalRayFilter();positionedRaysAndDegeneracies();intersectionDistanceLimit();roundedOpening();flankWindowStartsAtH();filteredSectionsAreBarriers();rejectedCornerIsLocalBarrier();acrossBandsAndGaps();nearbySheets(false);nearbySheets(true);periodicTrack();
 std::cout<<"Global feature-continuity checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
