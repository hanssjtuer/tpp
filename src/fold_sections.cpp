// Reference-line stations -> connected plane/mesh contours, across all patch labels.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include "band_io.hpp"
#include "geometry_output.hpp"
#include "region_growing.hpp"
#include "section_trace.hpp"

namespace {
struct Path {
  int band=0;std::pair<int,int> pair;
  std::vector<tpp::CurvePoint> points;
  std::set<int> faces;
};
}

int main(int argc,char** argv)
try {
  const auto start=std::chrono::steady_clock::now();
  if(argc>4)throw std::runtime_error("Usage: fold_sections [folder [model.ply [labels]]]");
  const std::filesystem::path folder=argc>1?argv[1]:"output/sr_cpp_fit";
  const std::string model=argc>2?argv[2]:"/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply";
  const std::string label_path=argc>3?argv[3]:tpp::defaultLabelsPath();
  const double extent=tpp::env_d("SECTION_HALF_LENGTH",.010);
  if(!std::isfinite(extent)||extent<=0)throw std::runtime_error("SECTION_HALF_LENGTH must be positive and finite");
  pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
  tpp::MeshTriangles triangles;std::vector<int> labels;
  if(!tpp::loadTriangleMesh(model,*cloud,triangles)||!tpp::loadSegmentationLabels(label_path,*cloud,labels))return 1;
  tpp::validateBandManifest(folder/"reference_manifest.json",model,*cloud,triangles);
  std::map<int,std::pair<int,int>> bands;
  tpp::CsvTable status_in((folder/"bands_status.csv").string());
  while(status_in.next()) {
    if(!bands.emplace(status_in.integer("band"),std::make_pair(status_in.integer("pair_a"),status_in.integer("pair_b"))).second)
      throw std::runtime_error("Duplicate band ID");
  }
  std::map<int,Path> paths;
  tpp::CsvTable path_in((folder/"reference_paths.csv").string());
  while(path_in.next()) {
    const int id=path_in.integer("curve"),band=path_in.integer("band"),source=path_in.integer("source_triangle");
    const auto pair=std::make_pair(path_in.integer("pair_a"),path_in.integer("pair_b"));
    if(!bands.count(band)||bands.at(band)!=pair)throw std::runtime_error("Invalid reference band");
    auto& path=paths[id];
    if(!path.points.empty()&&(path.band!=band||path.pair!=pair))throw std::runtime_error("Inconsistent reference metadata");
    path.band=band;path.pair=pair;
    const auto a=path_in.xyz("0"),b=path_in.xyz("1");
    if(path.points.empty())path.points.push_back(a);
    if(path_in.integer("segment")!=static_cast<int>(path.points.size()-1)||(path.points.back()-a).norm()>1e-10)
      throw std::runtime_error("Disconnected or unordered reference path");
    tpp::validateSourcePoint(a,source,*cloud,triangles);tpp::validateSourcePoint(b,source,*cloud,triangles);
    path.points.push_back(b);path.faces.insert(source);
  }
  struct Station {int band,curve,index;tpp::CurveStation sample;};
  std::vector<Station> samples;
  std::map<int,int> next;
  tpp::CsvTable station_in((folder/"section_stations.csv").string());
  while(station_in.next()) {
    Station row{station_in.integer("band"),station_in.integer("curve"),station_in.integer("station"),{}};
    if(!paths.count(row.curve)||paths.at(row.curve).band!=row.band||row.index!=next[row.curve]++)
      throw std::runtime_error("Invalid reference station order or curve");
    auto& s=row.sample;s.center=station_in.xyz();s.dir={station_in.number("tx"),station_in.number("ty"),station_in.number("tz")};
    s.arc=station_in.number("arc");s.source_triangle=station_in.integer("source_triangle");
    if(s.dir.norm()<1e-12||!paths.at(row.curve).faces.count(s.source_triangle))throw std::runtime_error("Invalid station tangent or source");
    s.dir.normalize();tpp::validateSourcePoint(s.center,s.source_triangle,*cloud,triangles);
    samples.push_back(row);
  }
  for(const auto& [id,path]:paths)if(!next.count(id))throw std::runtime_error("Missing reference stations");
  const auto topology=tpp::buildSectionTopology(triangles);
  std::ofstream status(folder/"sections_status.csv"),segments(folder/"sections_segments.csv"),rejected(folder/"sections_rejected_segments.csv");
  status << "band,curve,station,arc,x,y,z,tx,ty,tz,source_triangle,valid,reason,profile_segments,plane_error,support_a,support_b,support_other\n" << std::setprecision(17);
  const std::string header="band,curve,station,segment,source_triangle,side,label0,label1,label2,x0,y0,z0,x1,y1,z1\n";
  segments<<header<<std::setprecision(17);rejected<<header<<std::setprecision(17);
  std::vector<std::array<tpp::CurvePoint,2>> lines;
  std::size_t valid=0,other_segments=0;std::map<std::string,std::size_t> reasons;
  std::cout<<"Cross-sections: stations="<<samples.size()<<" half-length="<<extent<<"m; all patch labels allowed"<<std::endl;
  for(const auto& row:samples) {
    const auto& s=row.sample;
    const auto trace=tpp::traceSection(cloud,labels,triangles,topology,s,bands.at(row.band),extent,false);
    if(trace.valid)++valid;else ++reasons[trace.reason];
    double support_a=0,support_b=0,support_other=0;
    auto& stream=trace.valid?segments:rejected;
    for(std::size_t j=0;j<trace.sides.size();++j) {
      const auto& a=trace.points[j];const auto& b=trace.points[j+1];const double length=(b-a).norm();
      if(trace.sides[j]=='a')support_a+=length;else if(trace.sides[j]=='b')support_b+=length;else if(trace.sides[j]=='o')support_other+=length;
      const auto& tri=triangles[trace.source_triangles[j]];
      stream<<row.band<<','<<row.curve<<','<<row.index<<','<<j<<','<<trace.source_triangles[j]<<','<<trace.sides[j]<<','
            <<labels[tri[0]]<<','<<labels[tri[1]]<<','<<labels[tri[2]]<<','
            <<a.x()<<','<<a.y()<<','<<a.z()<<','<<b.x()<<','<<b.y()<<','<<b.z()<<'\n';
      if(trace.valid) {lines.push_back({a,b});if(trace.sides[j]=='o')++other_segments;}
    }
    status<<row.band<<','<<row.curve<<','<<row.index<<','<<s.arc<<','<<s.center.x()<<','<<s.center.y()<<','<<s.center.z()<<','
          <<s.dir.x()<<','<<s.dir.y()<<','<<s.dir.z()<<','<<s.source_triangle<<','<<trace.valid<<','<<trace.reason<<','
          <<trace.sides.size()<<','<<trace.max_plane_error<<','<<support_a<<','<<support_b<<','<<support_other<<'\n';
  }
  status.close();segments.close();rejected.close();
  if(!status||!segments||!rejected)throw std::runtime_error("Cannot write section files");
  tpp::writeLinePly(folder/"sections_lines.ply",lines,{0,135,235});
  const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  std::ofstream summary(folder/"sections_summary.json");
  summary<<"{\n  \"stations\": "<<samples.size()<<",\n  \"valid\": "<<valid<<",\n  \"segments\": "<<lines.size()
         <<",\n  \"segments_with_other_labels\": "<<other_segments<<",\n  \"restrict_labels\": false,\n  \"half_length_m\": "<<extent
         <<",\n  \"elapsed_seconds\": "<<seconds<<"\n}\n";
  summary.close();if(!summary)throw std::runtime_error("Cannot write section summary");
  std::cout<<"Reference curves="<<paths.size()<<" stations="<<samples.size()<<" valid="<<valid
           <<" other-label segments="<<other_segments<<" elapsed="<<seconds<<"s\n";
  for(const auto& [reason,count]:reasons)std::cout<<reason<<'='<<count<<'\n';
  return 0;
} catch(const std::exception& e) {std::cerr<<"fold_sections: "<<e.what()<<'\n';return 1;}
