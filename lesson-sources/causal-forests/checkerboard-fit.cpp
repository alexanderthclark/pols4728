// Reproduce the checkerboard experiment using the unmodified GRF 2.5.0 core.
#include "forest/ForestTrainers.h"
#include "forest/ForestPredictors.h"
#include "forest/ForestOptions.h"
#include "prediction/InstrumentalPredictionStrategy.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
using namespace grf;
using std::vector;

// Integer arithmetic is exactly reproducible in R doubles as well as C++.
double cate(double x1,double x2){return std::max(x1,x2)<.5 || std::min(x1,x2)>.5;}
struct Uniform { uint64_t state; double next(){ state=(16807*state)%2147483647; return double(state)/2147483647; } };
template<class V> void array(std::ostream& o,const V& v){o<<"[";for(size_t i=0;i<v.size();++i){if(i)o<<",";o<<v[i];}o<<"]";}
double quantile(vector<double> a,double p){std::sort(a.begin(),a.end());double u=p*(a.size()-1);size_t j=std::floor(u);return a[j]+(u-j)*(a[std::min(j+1,a.size()-1)]-a[j]);}
double mean(const vector<double>& a){return std::accumulate(a.begin(),a.end(),0.0)/a.size();}
struct Result {uint seed;double rmse,mae,meanLeaves,meanDepth,maxCheckError;std::array<double,4> quadrantMeans;vector<double> predictions;vector<std::array<double,2>> rootCuts;};
Result fit(size_t n,uint minNode,uint seed,uint trees,size_t side){
 Uniform random{seed};vector<double>x1(n),x2(n),w(n),y(n);for(size_t i=0;i<n;++i){x1[i]=random.next();x2[i]=random.next();w[i]=random.next()<.5;double eps=random.next()-.5;double tau=cate(x1[i],x2[i]);y[i]=4+x1[i]+w[i]*tau+eps;}
 vector<double> columns=x1;columns.insert(columns.end(),x2.begin(),x2.end());columns.insert(columns.end(),y.begin(),y.end());for(double z:w)columns.push_back(z-.5);
 Data data(columns,n,4);data.set_outcome_index(2);data.set_treatment_index(3);data.set_instrument_index(3);
 ForestOptions options(trees,2,.5,2,minNode,true,.5,true,.05,0,1,seed,false,{},0);
 auto forest=instrumental_trainer(0,true).train(data,options);
 size_t nq=side*side;vector<double> queries(2*nq);for(size_t iy=0;iy<side;++iy)for(size_t ix=0;ix<side;++ix){size_t k=ix+side*iy;queries[k]=(ix+.5)/side;queries[nq+k]=(iy+.5)/side;}
 Data newdata(queries,nq,2);auto native=instrumental_predictor(1).predict(forest,data,newdata,false);
 Result result{};result.seed=seed;result.predictions.resize(nq);result.quadrantMeans.fill(0);
 for(size_t k=0;k<nq;++k){double pred=native[k].get_predictions()[0];if(!std::isfinite(pred))throw std::runtime_error("Non-finite prediction");result.predictions[k]=pred;double tau=cate(queries[k],queries[nq+k]);result.rmse+=(pred-tau)*(pred-tau);result.mae+=std::abs(pred-tau);size_t q=(queries[k]>=.5)+2*(queries[nq+k]>=.5);result.quadrantMeans[q]+=pred/(nq/4.0);}
 result.rmse=std::sqrt(result.rmse/nq);result.mae/=nq;
 for(const auto& tree:forest.get_trees()){
  size_t count=0,maxDepth=0;std::function<void(size_t,size_t)> visit=[&](size_t node,size_t depth){if(tree->is_leaf(node)){++count;maxDepth=std::max(maxDepth,depth);}else{visit(tree->get_child_nodes()[0][node],depth+1);visit(tree->get_child_nodes()[1][node],depth+1);}};visit(tree->get_root_node(),0);result.meanLeaves+=count/double(trees);result.meanDepth+=maxDepth/double(trees);
  size_t root=tree->get_root_node();if(!tree->is_leaf(root))result.rootCuts.push_back({double(tree->get_split_vars()[root]),tree->get_split_values()[root]});
 }
 // Independently reconstruct 16 grid predictions as forest-weighted arm means.
 // Each tree contributes 1 / (B * estimation-leaf-size) to each neighbor.
 for(size_t iy: {side/8,3*side/8,5*side/8,7*side/8})for(size_t ix:{side/8,3*side/8,5*side/8,7*side/8}){
  size_t k=ix+side*iy;double st=0,sc=0,nt=0,nc=0;
  for(const auto& tree:forest.get_trees()){
   size_t node=tree->get_root_node();while(!tree->is_leaf(node)){size_t var=tree->get_split_vars()[node];double v=queries[var*nq+k];node=tree->get_child_nodes()[v<=tree->get_split_values()[node]?0:1][node];}
   const auto& ids=tree->get_leaf_samples()[node];if(ids.empty())throw std::runtime_error("Empty estimation leaf despite pruning");double weight=1.0/(trees*ids.size());for(size_t id:ids){if(w[id]){st+=weight*y[id];nt+=weight;}else{sc+=weight*y[id];nc+=weight;}}
  }
  double reconstructed=st/nt-sc/nc;result.maxCheckError=std::max(result.maxCheckError,std::abs(reconstructed-result.predictions[k]));
 }
 if(result.maxCheckError>1e-10)throw std::runtime_error("Forest weight reconstruction disagrees with native prediction");
 return result;
}
void metrics(std::ostream&o,const Result&r,bool full){o<<"{\"seed\":"<<r.seed<<",\"rmse\":"<<r.rmse<<",\"mae\":"<<r.mae<<",\"quadrantMeans\":";array(o,r.quadrantMeans);o<<",\"meanLeaves\":"<<r.meanLeaves<<",\"meanDepth\":"<<r.meanDepth<<",\"maxCheckError\":"<<r.maxCheckError;if(full){o<<",\"predictions\":";array(o,r.predictions);o<<",\"rootCuts\":[";for(size_t j=0;j<r.rootCuts.size();++j){if(j)o<<",";o<<"{\"feature\":"<<r.rootCuts[j][0]<<",\"threshold\":"<<r.rootCuts[j][1]<<"}";}o<<"]";}o<<"}";}
int main(int argc,char**argv){try{
 if(argc<2||argc>5){std::cerr<<"Usage: checkerboard-fit output.json [replicates=20] [grid-side=40] [trees=400]\n";return 1;}
 uint repetitions=argc>2?std::stoul(argv[2]):20;size_t side=argc>3?std::stoul(argv[3]):40;uint trees=argc>4?std::stoul(argv[4]):400;if(!repetitions||side<8||side%2||trees<2||trees%2)throw std::runtime_error("Need positive repetitions, even grid side >=8, even trees >=2");
 std::ofstream out(argv[1]);if(!out)throw std::runtime_error("Cannot open output");out<<std::setprecision(10);
 out<<"{\"meta\":{\"grfVersion\":\"2.5.0\",\"engine\":\"unmodified native GRF core\",\"nReplicates\":"<<repetitions<<",\"numTrees\":"<<trees<<",\"gridSize\":"<<side<<",\"gridOrder\":\"ix + gridSize * iy; x2 increases upward\",\"dataSeed\":4728,\"forestSeed\":4728,\"seedIncrement\":1,\"sampleFraction\":0.5,\"honestyFraction\":0.5,\"ciGroupSize\":2,\"mtry\":2,\"outcomeAdjustment\":false,\"knownPropensity\":0.5,\"baselinePrediction\":0.5,\"baselineRMSE\":0.5,\"baselineMAE\":0.5,\"quadrantOrder\":[\"low-low\",\"high-low\",\"low-high\",\"high-high\"],\"outcome\":\"Y = 4 + X1 + W*tau(X1,X2) + U(-0.5,0.5)\",\"truth\":\"tau = 1 when max(X1,X2) < 0.5 or min(X1,X2) > 0.5; 0 otherwise\",\"generator\":\"Park-Miller 16807 modulo 2147483647; four uniforms per row: X1,X2,W,noise\"},\"grid\":{\"size\":"<<side<<",\"x1\":[";
 for(size_t j=0;j<side;++j){if(j)out<<",";out<<(j+.5)/side;}out<<"],\"x2\":[";for(size_t j=0;j<side;++j){if(j)out<<",";out<<(j+.5)/side;}out<<"],\"truth\":[";for(size_t iy=0;iy<side;++iy)for(size_t ix=0;ix<side;++ix){if(ix||iy)out<<",";out<<((ix<side/2)==(iy<side/2));}out<<"]},\"configs\":[";
 bool first=true;for(size_t n:{2400,10000})for(uint minNode:{75,5}){
  auto begin=std::chrono::steady_clock::now();vector<Result> fits;for(uint r=0;r<repetitions;++r){fits.push_back(fit(n,minNode,4728+r,trees,side));std::cerr<<"n="<<n<<" leaf="<<minNode<<" replicate="<<r+1<<" rmse="<<fits.back().rmse<<" leaves="<<fits.back().meanLeaves<<" check="<<fits.back().maxCheckError<<"\n";}
  if(!first)out<<",";first=false;out<<"{\"id\":\"n"<<n<<"-leaf"<<minNode<<"\",\"n\":"<<n<<",\"minNodeSize\":"<<minNode<<",\"firstRun\":";metrics(out,fits[0],true);out<<",\"replicates\":[";vector<double>rmses,maes,leaves,depths;double maxError=0;for(size_t j=0;j<fits.size();++j){if(j)out<<",";metrics(out,fits[j],false);rmses.push_back(fits[j].rmse);maes.push_back(fits[j].mae);leaves.push_back(fits[j].meanLeaves);depths.push_back(fits[j].meanDepth);maxError=std::max(maxError,fits[j].maxCheckError);}double rm=mean(rmses),variance=0;for(double r:rmses)variance+=(r-rm)*(r-rm);out<<"],\"summary\":{\"rmseMean\":"<<rm<<",\"rmseSD\":"<<std::sqrt(variance/std::max<size_t>(1,fits.size()-1))<<",\"rmseQ10\":"<<quantile(rmses,.1)<<",\"rmseQ90\":"<<quantile(rmses,.9)<<",\"rmseMin\":"<<*std::min_element(rmses.begin(),rmses.end())<<",\"rmseMax\":"<<*std::max_element(rmses.begin(),rmses.end())<<",\"maeMean\":"<<mean(maes)<<",\"meanLeaves\":"<<mean(leaves)<<",\"meanDepth\":"<<mean(depths)<<",\"maxCheckError\":"<<maxError<<"}}";out.flush();std::cerr<<"Configuration finished in "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<" seconds\n";
 }
 out<<"]}\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
