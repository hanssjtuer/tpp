// Global continuity of measured cross-section features, independent of band/pair boundaries.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include "band_io.hpp"
#include "weld_continuity.hpp"

namespace wc=tpp::continuity;
int main(int argc,char** argv)
try {
  const auto start=std::chrono::steady_clock::now();
  if(argc>4)throw std::runtime_error("Usage: weld_continuity [folder [model.ply [labels]]]");
  const std::filesystem::path folder=argc>1?argv[1]:"output/sr_cpp_fit";
  const std::string model=argc>2?argv[2]:"/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply";
  const std::string label_path=argc>3?argv[3]:tpp::defaultLabelsPath();
  pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
  tpp::MeshTriangles triangles;std::vector<int> labels;
  if(!tpp::loadTriangleMesh(model,*cloud,triangles)||!tpp::loadSegmentationLabels(label_path,*cloud,labels))return 1;
  tpp::validateBandManifest(folder/"reference_manifest.json",model,*cloud,triangles);
  std::vector<wc::Section> sections;
  std::map<std::tuple<int,int,int>,int> index;
  std::map<int,double> previous_arc;
  std::vector<double> steps,mesh_lengths;
  tpp::CsvTable status((folder/"sections_status.csv").string());
  while(status.next()) {
    if(status.integer("valid")==0)continue;
    wc::Section s;s.id=sections.size();s.band=status.integer("band");s.curve=status.integer("curve");s.station=status.integer("station");
    s.origin=status.xyz();s.axis={status.number("tx"),status.number("ty"),status.number("tz")};
    if(s.axis.norm()<1e-12)throw std::runtime_error("Invalid section axis");s.axis.normalize();
    const double arc=status.number("arc");
    if(previous_arc.count(s.curve)&&arc>previous_arc[s.curve])steps.push_back(arc-previous_arc[s.curve]);
    previous_arc[s.curve]=arc;
    if(!index.emplace(status.key(),s.id).second)throw std::runtime_error("Duplicate section");
    sections.push_back(std::move(s));
  }
  tpp::CsvTable segments((folder/"sections_segments.csv").string());
  while(segments.next()) {
    const auto key=segments.key();if(!index.count(key))throw std::runtime_error("Unknown section contour");
    auto& s=sections[index.at(key)];
    if(segments.integer("segment")!=static_cast<int>(s.faces.size()))throw std::runtime_error("Unordered section contour");
    const int face=segments.integer("source_triangle");
    const auto a=segments.xyz("0"),b=segments.xyz("1");
    tpp::validateSourcePoint(a,face,*cloud,triangles);tpp::validateSourcePoint(b,face,*cloud,triangles);
    if(std::abs((a-s.origin).dot(s.axis))>1e-8||std::abs((b-s.origin).dot(s.axis))>1e-8)
      throw std::runtime_error("Section contour left its cutting plane");
    if(s.points.empty())s.points.push_back(a);
    if((s.points.back()-a).norm()>1e-9)throw std::runtime_error("Disconnected section contour");
    s.points.push_back(b);s.faces.push_back(face);wc::Vec n=wc::Vec::Zero();
    for(int v:triangles[face]) {
      wc::Vec normal=cloud->points[v].getNormalVector3fMap().cast<double>();
      if(normal.norm()>1e-12)n+=normal.normalized();
    }
    if(n.norm()>1e-12)n.normalize();s.normals.push_back(n);
    if((b-a).norm()>1e-10)mesh_lengths.push_back((b-a).norm());
  }
  const double step=steps.empty()?.0006:wc::median(steps);
  const double mesh_scale=mesh_lengths.empty()?step:wc::median(mesh_lengths);
  const double feature_scale=std::max(2*step,3*mesh_scale);
  std::size_t next=0;
  // Forward normal-ray intersection is the gate BEFORE any association graph. Every station is
  // measured first so that the along-track vote can see the neighbouring stations.
  std::vector<wc::Feature> measured;
  for(const auto& s:sections)
    for(auto f:wc::features(s,feature_scale)) {
      f.id=measured.size();tpp::validateSourcePoint(f.point,f.face,*cloud,triangles);
      measured.push_back(f);
    }
  const double vote_radius=8*std::max(step,mesh_scale);
  const int vote_dropped=wc::alongTrackVote(measured,vote_radius);
  std::vector<wc::Feature> candidates;std::size_t rejected_features=0;
  std::vector<int> eligible_index;
  std::set<std::pair<int,int>> normal_barriers;
  std::vector<std::array<wc::Vec,2>> retained_contours,normal_rays;
  std::ofstream analysis(folder/"section_normal_intersections.csv");
  analysis<<"band,curve,station,features,resolved_intersections,retained_features,kept,reason\n"<<std::setprecision(17);
  std::size_t retained_sections=0,unresolved_normals=0;
  std::map<std::string,std::size_t> normal_reasons;
  for(const auto& s:sections) {
    std::size_t kept=0,resolved=0,measured_here=0;
    while(next<measured.size()&&measured[next].section==s.id) {
      const auto& f=measured[next++];++measured_here;
      eligible_index.push_back(-1);++normal_reasons[f.rays.reason];
      if(f.rays.valid)++resolved;else ++unresolved_normals;
      if(wc::retainedByNormals(f)&&2*f.vote_support>=f.vote_total) {
        eligible_index.back()=candidates.size();candidates.push_back(f);++kept;
        normal_rays.push_back({f.rays.left_origin,f.rays.point});
        normal_rays.push_back({f.rays.right_origin,f.rays.point});
      } else ++rejected_features;
    }
    if(kept) {
      ++retained_sections;
      for(std::size_t i=0;i+1<s.points.size();++i)retained_contours.push_back({s.points[i],s.points[i+1]});
    } else normal_barriers.emplace(s.curve,s.station);
    const std::string reason=kept?"kept":measured_here?"no_forward_normal_intersection":"no_section_feature";
    analysis<<s.band<<','<<s.curve<<','<<s.station<<','<<measured_here<<','<<resolved<<','<<kept<<','
            <<(kept?1:0)<<','<<reason<<'\n';
  }
  if(next!=measured.size())throw std::runtime_error("Feature without its section");
  analysis.close();if(!analysis)throw std::runtime_error("Cannot write normal-ray analysis");
  tpp::writeLinePly(folder/"sections_normal_filtered_lines.ply",retained_contours,{0,135,235});
  tpp::writeLinePly(folder/"section_normal_rays.ply",normal_rays,{210,60,210});
  std::cout<<"Forward normal-ray filter: sections="<<sections.size()<<" retained="<<retained_sections
           <<" measured features="<<measured.size()<<" retained features="<<candidates.size()
           <<"; both signed ray distances must be positive and <= "<<wc::kMaxNormalIntersectionDistance
           <<" m in most stations within "<<vote_radius<<" m; vote dropped="
           <<vote_dropped<<std::endl;
  const auto chains=wc::chainWelds(candidates,vote_radius,3*std::max(step,mesh_scale));
  std::vector<int> point_weld(candidates.size());
  for(std::size_t w=0;w<chains.size();++w)for(int i:chains[w].points)point_weld[i]=static_cast<int>(w);
  const std::size_t closed_welds=static_cast<std::size_t>(std::count_if(chains.begin(),chains.end(),[](const auto& c){return c.closed;}));
  std::ofstream points(folder/"welds_points.csv");
  points<<"point,weld,feature,band,curve,station,source_triangle,x,y,z,normal_x,normal_y,normal_z,"
          "approach_x,approach_y,approach_z\n"<<std::setprecision(17);
  std::vector<wc::Vec> approach_of(candidates.size());
  for(std::size_t i=0;i<candidates.size();++i) {
    const auto& f=candidates[i];
    wc::Vec normal=wc::Vec::Zero();
    for(int v:triangles[f.face]) {
      const wc::Vec n=cloud->points[v].getNormalVector3fMap().cast<double>();
      if(n.norm()>1e-12)normal+=n.normalized();
    }
    if(normal.norm()>1e-12)normal.normalize();
    // The bisector of both outward flank normals leaves the groove where a torch would enter it.
    wc::Vec approach=f.rays.left_normal+f.rays.right_normal;
    if(approach.norm()>1e-12)approach.normalize();
    approach_of[i]=approach;
    points<<i<<','<<point_weld[i]<<','<<f.id<<','<<f.band<<','<<f.curve<<','<<f.station<<','<<f.face<<','
          <<f.point.x()<<','<<f.point.y()<<','<<f.point.z()<<','
          <<normal.x()<<','<<normal.y()<<','<<normal.z()<<','
          <<approach.x()<<','<<approach.y()<<','<<approach.z()<<'\n';
  }
  points.close();if(!points)throw std::runtime_error("Cannot write welding points");
  // Joined points are drawn as lines, closed as rings.
  std::vector<std::array<wc::Vec,2>> weld_lines;
  for(const auto& chain:chains)
    for(std::size_t k=0;k+1<chain.points.size()||chain.closed&&k<chain.points.size();++k)
      weld_lines.push_back({candidates[chain.points[k]].point,candidates[chain.points[(k+1)%chain.points.size()]].point});
  // Each approach direction is a flat arrow lying in the plane of the approach and the weld.
  const double arrow_length=8*feature_scale,arrow_spacing=1.5*arrow_length,shaft_half_width=.4*feature_scale,
               head_length=3*feature_scale,head_half_width=1.2*feature_scale;
  std::vector<wc::Vec> vertices;std::vector<std::array<int,3>> faces;
  for(const auto& chain:chains) {
    const std::size_t n=chain.points.size();double since=arrow_spacing;
    for(std::size_t k=0;k<n;++k) {
      const auto& f=candidates[chain.points[k]];const wc::Vec d=approach_of[chain.points[k]];
      if(k&&n)since+=(f.point-candidates[chain.points[k-1]].point).norm();
      if(since<arrow_spacing)continue;
      since=0;
      const std::size_t previous=chain.closed?(k+n-1)%n:k?k-1:0,next=chain.closed?(k+1)%n:std::min(k+1,n-1);
      wc::Vec tangent=candidates[chain.points[next]].point-candidates[chain.points[previous]].point;
      tangent-=d*d.dot(tangent);
      if(tangent.norm()<1e-12)tangent=next==previous?d.unitOrthogonal():wc::Vec::Zero();
      if(tangent.norm()<1e-12)continue;
      const wc::Vec t=tangent.normalized(),s=d.cross(t),base=f.point+(arrow_length-head_length)*d;
      const int v=static_cast<int>(vertices.size());
      vertices.insert(vertices.end(),{f.point-shaft_half_width*s,f.point+shaft_half_width*s,base-shaft_half_width*s,
          base+shaft_half_width*s,base-head_half_width*s,base+head_half_width*s,f.point+arrow_length*d});
      faces.insert(faces.end(),{{v,v+1,v+2},{v+1,v+3,v+2},{v+4,v+5,v+6}});
    }
  }
  std::ofstream features(folder/"section_candidates.csv");
  features<<"feature,band,curve,station,contour_node,source_triangle,x,y,z,kind,feature_kind,turn_deg,wide_turn_deg,width,quality,normal_intersection_valid,normal_kept,normal_reason,left_normal_distance,right_normal_distance,normal_residual,left_origin_x,left_origin_y,left_origin_z,left_normal_x,left_normal_y,left_normal_z,right_origin_x,right_origin_y,right_origin_z,right_normal_x,right_normal_y,right_normal_z,intersection_x,intersection_y,intersection_z,vote_support,vote_total\n"<<std::setprecision(17);
  for(const auto& f:measured) {
    const auto& r=f.rays;
    features<<f.id<<','<<f.band<<','<<f.curve<<','<<f.station<<','<<f.node<<','<<f.face<<','
            <<f.point.x()<<','<<f.point.y()<<','<<f.point.z()<<','<<(f.kind>0?"valley":"ridge")<<','
            <<(f.rounded?"round_transition_center":"localized_corner")<<','<<f.angle*180/M_PI<<','<<f.wide_angle*180/M_PI<<','
            <<f.width<<','<<f.quality<<','<<r.valid<<','<<(eligible_index[f.id]>=0)<<','<<r.reason<<','
            <<r.left_distance<<','<<r.right_distance<<','<<r.residual<<','
            <<r.left_origin.x()<<','<<r.left_origin.y()<<','<<r.left_origin.z()<<','
            <<r.left_normal.x()<<','<<r.left_normal.y()<<','<<r.left_normal.z()<<','
            <<r.right_origin.x()<<','<<r.right_origin.y()<<','<<r.right_origin.z()<<','
            <<r.right_normal.x()<<','<<r.right_normal.y()<<','<<r.right_normal.z()<<','
            <<r.point.x()<<','<<r.point.y()<<','<<r.point.z()<<','
            <<f.vote_support<<','<<f.vote_total<<'\n';
  }
  features.close();if(!features)throw std::runtime_error("Cannot write continuity outputs");
  tpp::writeLinePly(folder/"welds_lines.ply",weld_lines,{0,210,90});
  tpp::writeTrianglePly(folder/"welds_arrows.ply",vertices,faces,{255,140,0});
  for(const char* name:{"section_angles.csv","sections_angle_filtered_lines.ply","exterior_angle_filter.png",
      "continuity_associations.csv","continuity_tracks.csv","welds.csv","welds_segments.csv",
      "welds_gap_lines.ply","ridge_tracks_lines.ply","welds_normals.ply","welds_normals_lines.ply"})
    std::filesystem::remove(folder/name);
  const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  std::ofstream summary(folder/"continuity_summary.json");
  summary<<"{\n  \"sections\": "<<sections.size()<<",\n  \"features\": "<<measured.size()
         <<",\n  \"filter\": \"forward_outward_normal_rays\""
         <<",\n  \"normal_intersection_max_distance_m\": "<<wc::kMaxNormalIntersectionDistance
         <<",\n  \"flank_window_inner_h\": 1,\n  \"flank_window_outer_h\": 2"
         <<",\n  \"along_track_vote_radius_m\": "<<vote_radius<<",\n  \"along_track_vote_window_stations\": 2"
         <<",\n  \"along_track_vote_dropped_features\": "<<vote_dropped
         <<",\n  \"normal_retained_features\": "<<candidates.size()<<",\n  \"normal_rejected_features\": "<<rejected_features
         <<",\n  \"unresolved_normal_features\": "<<unresolved_normals
         <<",\n  \"normal_retained_sections\": "<<retained_sections<<",\n  \"normal_rejected_sections\": "<<sections.size()-retained_sections
         <<",\n  \"welding_points\": "<<candidates.size()
         <<",\n  \"welds\": "<<chains.size()<<",\n  \"closed_welds\": "<<closed_welds
         <<",\n  \"arrow_length_m\": "<<arrow_length<<",\n  \"arrow_spacing_m\": "<<arrow_spacing
         <<",\n  \"station_step_m\": "<<step<<",\n  \"mesh_scale_m\": "<<mesh_scale<<",\n  \"feature_scale_m\": "<<feature_scale
         <<",\n  \"normal_reason_counts\": {";
  bool first_reason=true;
  for(const auto& [reason,count]:normal_reasons) {
    if(!first_reason)summary<<',';first_reason=false;
    summary<<"\n    \""<<reason<<"\": "<<count;
  }
  summary<<"\n  },\n  \"elapsed_seconds\": "<<seconds<<"\n}\n";
  summary.close();if(!summary)throw std::runtime_error("Cannot write continuity summary");
  std::cout<<"Welding points="<<candidates.size()<<" in "<<chains.size()<<" joined lines ("<<closed_welds<<" closed); elapsed="<<seconds<<"s\n";
  return 0;
} catch(const std::exception& e) {std::cerr<<"weld_continuity: "<<e.what()<<'\n';return 1;}
