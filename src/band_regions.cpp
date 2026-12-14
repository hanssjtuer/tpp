// Export connected mesh bands directly from saved, filled labels. No reference-path extraction.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include "seam.hpp"
#include "segmentation_labels.hpp"

int main(int argc,char**argv)
try{
  const std::string model=argc>1?argv[1]:"/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply";
  const std::string prefix=argc>2?argv[2]:"output/band_regions";
  const std::string labels_path=argc>3?argv[3]:tpp::defaultLabelsPath();
  const double radius=std::getenv("BAND_RADIUS")?std::stod(std::getenv("BAND_RADIUS")):.010;
  const int min_points=std::getenv("BAND_MIN_POINTS")?std::stoi(std::getenv("BAND_MIN_POINTS")):4;
  if(!std::isfinite(radius)||radius<0||min_points<1)throw std::runtime_error("Invalid band settings");
  pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
  tpp::MeshTriangles triangles;std::vector<int>labels;
  if(!tpp::loadTriangleMesh(model,*cloud,triangles)||!tpp::loadSegmentationLabels(labels_path,*cloud,labels))return 1;
  const auto bands=tpp::findCrossBands(cloud,labels,triangles,radius,min_points);
  const auto parent=std::filesystem::path(prefix).parent_path();if(!parent.empty())std::filesystem::create_directories(parent);
  std::ofstream vertices(prefix+"_vertices.csv"),status(prefix+"_status.csv"),manifest(prefix+"_manifest.json");
  if(!vertices||!status||!manifest)throw std::runtime_error("Cannot write band region files");
  vertices<<"band,vertex,label\n";status<<"band,component,pair_a,pair_b,vertices,boundary_edges\n";
  for(const auto&band:bands){
    status<<band.id<<','<<band.component<<','<<band.pair.first<<','<<band.pair.second<<','<<band.points.size()<<','<<band.boundary_edges.size()<<'\n';
    for(int v:band.points)vertices<<band.id<<','<<v<<','<<labels[v]<<'\n';
  }
  manifest<<std::setprecision(15)<<"{\n  \"model\": "<<std::quoted(std::filesystem::absolute(model).string())
    <<",\n  \"labels\": "<<std::quoted(std::filesystem::absolute(labels_path).string())
    <<",\n  \"vertex_count\": "<<cloud->size()<<",\n  \"triangle_count\": "<<triangles.size()
    <<",\n  \"fingerprint\": \""<<tpp::cloudFingerprint(*cloud)<<"\",\n  \"band_radius_m\": "<<radius
    <<",\n  \"band_min_points\": "<<min_points<<",\n  \"bands\": "<<bands.size()<<",\n  \"reference_paths_computed\": false\n}\n";
  vertices.close();status.close();manifest.close();if(!vertices||!status||!manifest)throw std::runtime_error("Incomplete band region files");
  std::cout<<"Exported "<<bands.size()<<" connected bands directly from filled labels; reference paths computed: 0\n";
  return 0;
}catch(const std::exception&e){std::cerr<<"band_regions: "<<e.what()<<'\n';return 1;}
