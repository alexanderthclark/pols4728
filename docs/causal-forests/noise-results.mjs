const NS = 'http://www.w3.org/2000/svg';
const C = {blue:'#234e70',rust:'#a54f32',ink:'#242424',muted:'#606060',rule:'#767676',zero:'#f7f7f7'};
const clamp = x => Math.max(0,Math.min(1,x));
const fixed = x => Number(x).toFixed(3);
function add(parent,tag,attrs={},content){
  const el=document.createElementNS(NS,tag);
  for(const [key,value] of Object.entries(attrs))el.setAttribute(key,value);
  if(content!==undefined)el.textContent=content;
  parent.append(el);return el;
}
function label(parent,x,y,content,{size=14,anchor='start',fill=C.muted,...attrs}={}){
  return add(parent,'text',{x,y,'text-anchor':anchor,style:`font:${size}px Arial,Helvetica,sans-serif;fill:${fill}`,...attrs},content);
}
function line(parent,x1,y1,x2,y2,attrs={}){
  return add(parent,'line',{x1,y1,x2,y2,stroke:C.rule,'stroke-width':1,...attrs});
}
function color(value){
  const t=clamp(value),lo=[247,247,247],hi=[35,78,112];
  return `rgb(${lo.map((v,i)=>Math.round(v+(hi[i]-v)*t)).join(',')})`;
}
function checkData(data){
  if(data.configs.length!==5)throw new Error('Noise comparison needs five fitted configurations.');
  for(const [i,config] of data.configs.entries()){
    if(config.noiseColumns!==[0,2,10,50,100][i]||!Number.isFinite(config.summary.rmseMean)||config.firstRun.predictions.length!==data.meta.gridSize**2||config.firstRun.predictions.some(v=>!Number.isFinite(v)))throw new Error('Invalid noise-study export.');
  }
}
function heatmap(parent,width,height,config,gridSize){
  const side=Math.min(300,height-101,width-106),x=(width-side-20)/2,y=(height-side-80)/2+30;
  label(parent,x+side/2,y-25,`${config.noiseColumns} noise columns`,{size:16,anchor:'middle',fill:C.blue});
  label(parent,x+side/2,y-7,`One fit · RMSE ${fixed(config.firstRun.rmse)}`,{size:13,anchor:'middle'});
  const group=add(parent,'g',{'data-noise-fit':config.noiseColumns}),cell=side/gridSize;
  config.firstRun.predictions.forEach((value,k)=>{
    const ix=k%gridSize,iy=Math.floor(k/gridSize);
    add(group,'rect',{x:x+ix*cell,y:y+(gridSize-1-iy)*cell,width:cell+.03,height:cell+.03,fill:color(value),'data-cate':value});
  });
  // The closed square communicates the covariates' actual unit-box domain.
  add(parent,'rect',{x,y,width:side,height:side,fill:'none',stroke:C.rule});
  for(const v of [0,.5,1]){
    line(parent,x+v*side,y+side,x+v*side,y+side+4);
    label(parent,x+v*side,y+side+18,String(v),{size:13,anchor:'middle'});
    line(parent,x-4,y+(1-v)*side,x,y+(1-v)*side);
    label(parent,x-8,y+(1-v)*side+4,String(v),{size:13,anchor:'end'});
  }
  label(parent,x+side/2,y+side+41,'Voter ideology',{anchor:'middle'});
  label(parent,x-40,y+side/2,'Canvasser ideology',{anchor:'middle',transform:`rotate(-90 ${x-40} ${y+side/2})`});
  const defs=add(parent,'defs'),id='noise-cate-scale',gradient=add(defs,'linearGradient',{id,x1:'0%',y1:'100%',x2:'0%',y2:'0%'});
  add(gradient,'stop',{offset:'0%','stop-color':C.zero});add(gradient,'stop',{offset:'100%','stop-color':C.blue});
  const lx=x+side+15;
  add(parent,'rect',{x:lx,y,width:8,height:side,fill:`url(#${id})`,stroke:'#dedede','stroke-width':.6});
  label(parent,lx+15,y+4,'+1',{size:12});label(parent,lx+15,y+side+4,'0',{size:12});
  label(parent,lx+4,y-8,'CATE',{size:12,anchor:'middle'});
}
function bars(parent,x,y,width,height,configs,active,nReplicates,narrow){
  const left=narrow?47:56,right=52,x0=x+left,plotWidth=width-left-right;
  const rowGap=Math.min(53,(height-104)/5),firstY=y+68,barHeight=Math.min(24,rowGap*.54);
  const axisY=firstY+4*rowGap+barHeight/2+15;
  const scale=value=>x0+value/.5*plotWidth;
  label(parent,x+(width/2),y+17,'Mean CATE RMSE',{size:16,anchor:'middle',fill:C.blue});
  label(parent,x+(width/2),y+36,`${nReplicates} simulated datasets`,{size:13,anchor:'middle'});
  label(parent,x0-12,y+53,'Noise',{size:13,anchor:'end'});
  // Equal-width categorical rows avoid suggesting evenly spaced noise counts.
  // Quantitative bar lengths retain a fixed zero-to-0.5 scale at every step.
  const baseline=scale(.5);
  line(parent,baseline,firstY-barHeight/2-4,baseline,axisY,{stroke:C.muted,'stroke-dasharray':'4 4'});
  configs.forEach((config,i)=>{
    const yy=firstY+i*rowGap,reached=i<=active,current=i===active,fill=current?C.rust:C.blue;
    label(parent,x0-12,yy+5,String(config.noiseColumns),{anchor:'end',fill:reached?(current?C.rust:C.ink):C.muted});
    if(!reached)return;
    const value=config.summary.rmseMean;
    add(parent,'rect',{x:x0,y:yy-barHeight/2,width:value/.5*plotWidth,height:barHeight,fill,'data-noise-columns':config.noiseColumns,'data-rmse':value,'data-current':current});
    label(parent,scale(value)+7,yy+5,fixed(value),{fill:current?C.rust:C.ink});
  });
  line(parent,x0,axisY,baseline,axisY);
  for(const v of [0,.25,.5]){
    line(parent,scale(v),axisY,scale(v),axisY+4);
    label(parent,scale(v),axisY+21,v===0?'0':v===.5?'0.5':'0.25',{size:13,anchor:'middle'});
  }
  label(parent,x0+plotWidth/2,axisY+43,'Constant 0.5: RMSE 0.500',{size:13,anchor:'middle'});
}

/** Scroll selects recorded fits; neither their predictions nor errors are interpolated. */
export function drawNoiseResults(svg,width,height,progress,data){
  checkData(data);
  const active=Math.min(4,Math.floor(clamp(progress)*5)),config=data.configs[active],narrow=width<700;
  const root=add(svg,'g',{'data-noise-results':'true','data-noise-columns':config.noiseColumns});
  if(narrow){
    bars(root,0,Math.max(0,(height-360)/2),width,Math.min(height,360),data.configs,active,data.meta.nReplicates,true);
  }else{
    const heatWidth=Math.min(width*.47,490),barX=heatWidth+30;
    heatmap(root,heatWidth,height,config,data.meta.gridSize);
    const chartHeight=Math.min(height,395),chartY=Math.max(0,(height-chartHeight)/2);
    bars(root,barX,chartY,width-barX-8,chartHeight,data.configs,active,data.meta.nReplicates,false);
  }
  if(config.noiseColumns===0)return 'With only two covariates, either first-split variable is useful.';
  const fraction=(100*config.summary.signalRootFractionMean).toFixed(1);
  return `With ${config.noiseColumns} noise columns, ${fraction}% of first splits use either useful covariate.`;
}
