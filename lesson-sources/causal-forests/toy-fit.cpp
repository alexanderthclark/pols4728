#include "forest/ForestTrainers.h"
#include "forest/ForestPredictors.h"
#include "forest/ForestOptions.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace grf;
using std::vector;

template<class V> void array(std::ostream& out, const V& values) {
  out << "[";
  for (size_t i=0;i<values.size();++i) { if(i) out<<","; out<<values[i]; }
  out << "]";
}
int main(int argc,char** argv) {
  if(argc != 3) { std::cerr << "Usage: toy-fit input.csv raw-forest.json\n"; return 1; }
  std::ifstream in(argv[1]);
  std::ofstream out(argv[2]); out << std::setprecision(15);
  if(!in || !out) { std::cerr << "Could not open input or output\n"; return 1; }
  std::string row; std::getline(in,row);
  vector<double> p,m,w,y;
  while (std::getline(in,row)) {
    std::replace(row.begin(),row.end(),',',' ');
    std::istringstream s(row); double a,b,c,d;
    if(s>>a>>b>>c>>d) { p.push_back(a);m.push_back(b);w.push_back(c);y.push_back(d); }
  }
  const size_t n=p.size();
  if(n < 1000) { std::cerr << "Expected the complete teaching sample\n"; return 1; }
  vector<double> raw=p;raw.insert(raw.end(),m.begin(),m.end());raw.insert(raw.end(),y.begin(),y.end());
  Data regression(raw,n,3);regression.set_outcome_index(2);
  auto options=[](uint trees,uint group,uint minLeaf,uint seed) {
    return ForestOptions(trees,group,.5,2,minLeaf,true,.5,true,.05,0,1,seed,false,{},0);
  };
  auto base=regression_trainer().train(regression,options(100,1,5,4728));
  auto oob=regression_predictor(1).predict_oob(base,regression,false);
  vector<double> pred(n),resY(n),resW(n);
  for(size_t i=0;i<n;++i){pred[i]=oob[i].get_predictions()[0];resY[i]=y[i]-pred[i];resW[i]=w[i]-.5;}
  vector<double> centered=p;centered.insert(centered.end(),m.begin(),m.end());centered.insert(centered.end(),resY.begin(),resY.end());centered.insert(centered.end(),resW.begin(),resW.end());
  Data data(centered,n,4);data.set_outcome_index(2);data.set_treatment_index(3);data.set_instrument_index(3);
  auto forest=instrumental_trainer(0,true).train(data,options(400,2,75,4728));
  vector<double> grid;
  grid.push_back(.72);
  for(int j=0;j<=40;++j)grid.push_back(j/40.0);
  grid.insert(grid.end(),42,.25);
  Data queries(grid,42,2);
  auto predictions=instrumental_predictor(1).predict(forest,data,queries,true);
  out<<"{\"x1\":";array(out,p);out<<",\"x2\":";array(out,m);out<<",\"W\":";array(out,w);out<<",\"Y\":";array(out,y);out<<",\"mhat\":";array(out,pred);out<<",\"prediction\":[";
  for(size_t i=0;i<predictions.size();++i){if(i)out<<",";out<<predictions[i].get_predictions()[0];}
  out<<"],\"se\":["; for(size_t i=0;i<predictions.size();++i){if(i)out<<",";out<<sqrt(predictions[i].get_variance_estimates()[0]);} out<<"],\"trees\":[";
  for(size_t b=0;b<forest.get_trees().size();++b){
    const auto& t=forest.get_trees()[b];if(b)out<<",";out<<"{\"root\":"<<t->get_root_node()<<",\"nodes\":[";
    for(size_t j=0;j<t->get_split_vars().size();++j){
      if(j)out<<",";
      if(t->is_leaf(j)){out<<"{\"ids\":";array(out,t->get_leaf_samples()[j]);out<<"}";}
      else{out<<"["<<t->get_split_vars()[j]<<","<<t->get_split_values()[j]<<","<<t->get_child_nodes()[0][j]<<","<<t->get_child_nodes()[1][j]<<"]";}
    }
    out<<"]";
    out<<",\"sample\":";array(out,t->get_drawn_samples());
    out<<"}";
  }
  out<<"]}\n";
}
