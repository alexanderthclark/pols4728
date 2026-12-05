import { socksAttention, socksPattern } from './socks-model.mjs?v=architecture-binary-40';
import { createGeneralSocksScenes } from './socks-general-scenes.mjs?v=simple-matching-47';

// Derive the successful attention family before constructing one finite-softmax example.
// The supplied drawing helpers keep math in the lesson's shared LaTeX renderer.
export function createSocksScenes({m,text,line,rect,circle,C,ease,lerp,clamp,num}) {
  const forward=socksAttention();
  const reverse=socksAttention({reverse:true});
  const noPosition=socksAttention({position:false});
  const uniform=socksAttention({uniform:true});
  const blue=C.blue, rust=C.rust;
  const identityColor=token=>token==='socks'?blue:rust;
  // Keep complete explanations in the reading version; the diagram carries the calculation.
  const stage=(caption,keepEquation=false)=>({caption,detail:'',visual:'',...(!keepEquation?{equation:''}:{})});
  const identifiabilityNote='<a href="https://arxiv.org/abs/1908.04211">Brunner et al. (2020)</a> show something stronger: under suitable conditions, different attention matrices produce the same entire head output, with value and output transformations held fixed.';
  const svgGroup=(content,opacity=1)=>`<g opacity="${clamp(opacity)}">${content}</g>`;
  const array=(data)=>`\\begin{bmatrix}${data.map(row=>row.map(value=>typeof value==='string'?value:num(value)).join('&')).join('\\\\')}\\end{bmatrix}`;
  function icon(token,x,y,size=100,opacity=1) {
    const color=identityColor(token);
    const sock=`<path d="M-22-45H15V-5L40 13Q50 22 39 35Q30 46 17 38L-17 16Q-26 10-26-2Z" fill="#fff" stroke="${color}" stroke-width="3" stroke-linejoin="round"/><path d="M-23-31H15 M-23-25H15 M-24 2Q-10 1-8 20 M25 7Q15 18 14 35" fill="none" stroke="${color}" stroke-width="2"/>`;
    const shoe=`<path d="M-46 8L-35-22Q-23-15-12-18L13 4L36 11Q48 15 48 28H-49Z" fill="#fff" stroke="${color}" stroke-width="3" stroke-linejoin="round"/><path d="M-48 21H47 M-20-8L-8-16 M-10 0L2-9 M1 7L12-1 M-37-19L-40 10" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round"/>`;
    return `<g transform="translate(${x} ${y}) scale(${size/100})" opacity="${opacity}">${token==='socks'?sock:shoe}</g>`;
  }
  function slotLabels(y=358,withPosition=false) {
    let out=line(92,y-24,548,y-24,C.rule,1.5)+text('first',175,y+12,24,C.muted)+text('second',465,y+12,24,C.muted);
    if(withPosition)out+=m('p_1=+1',175,y+62,180,50,29,blue)+m('p_2=-1',465,y+62,180,50,29,rust);
    return out;
  }
  function sequence(t,{swap=false,position=false,y=205,size=130}={}) {
    const p=swap?ease(t):0;
    const sx=lerp(175,465,p),hx=lerp(465,175,p);
    let out=icon('socks',sx,y-70*Math.sin(Math.PI*p),size)+icon('shoes',hx,y+70*Math.sin(Math.PI*p),size);
    out+=text('socks',sx,y-70*Math.sin(Math.PI*p)+82,26,blue)+text('shoes',hx,y+70*Math.sin(Math.PI*p)+82,26,rust);
    out+=slotLabels(358,position);
    return out;
  }
  function cellMatrix(data,{x=245,y=175,cw=78,ch=88,rowTokens=null,heat=false,highlight=-1,reveal=1}={}) {
    let out='';
    for(let i=0;i<data.length;i++) {
      const alpha=clamp(reveal*data.length-i);
      let row='';
      if(rowTokens)row+=text(rowTokens[i],x-24,y+i*ch+ch/2+9,25,identityColor(rowTokens[i]),'end');
      for(let j=0;j<data[i].length;j++) {
        const value=data[i][j];
        const fill=heat?`rgba(35,78,112,${.05+.72*Number(value)})`:j===highlight?'#f6ebe6':'#f5f5f2';
        row+=rect(x+j*cw+3,y+i*ch+3,cw-6,ch-6,fill,'none',5);
        row+=m(typeof value==='string'?value:num(value),x+j*cw+cw/2,y+i*ch+ch/2,cw-4,ch-4,29,heat&&Number(value)>.7?'#fff':C.ink);
      }
      out+=svgGroup(row,alpha);
    }
    const w=data[0].length*cw,h=data.length*ch;
    return out+`<path d="M${x-4} ${y}h-8v${h}h8 M${x+w+4} ${y}h8v${h}h-8" fill="none" stroke="${C.ink}" stroke-width="1.5"/>`;
  }
  function task(t) {
    const p=ease(t);
    let out=text('The same two items. A different order.',320,53,25,C.muted)+sequence(t,{swap:true});
    if(p<.12)out+=m('y_{\\mathrm{target}}=1',320,475,430,60,34,blue);
    else if(p>.88)out+=m('y_{\\mathrm{target}}=0',320,475,430,60,34,rust);
    else out+=text('Order is the information we need.',320,475,25,C.muted);
    return out;
  }
  function architecture(t) {
    const p=clamp(t),mix=ease(clamp((p-.2)/.5));
    const arrow=(x1,y1,x2,y2)=>line(x1,y1,x2,y2,C.muted,1.5,'marker-end="url(#arrow)"');
    let out=rect(150,22,340,82,'#fff',C.blue,5,'stroke-width="1.5"')
      +text('Linear regression head',320,49,26,C.blue)
      +m('\\hat y=b+r\\beta',320,82,320,48,30,C.blue)
      +arrow(320,155,320,110)
      +rect(150,155,340,85,'#fff',C.teal,5,'stroke-width="1.5"')
      +text('Mean pooling',320,181,26,C.teal)
      +m('r=\\tfrac12(h_1+h_2)',320,216,330,48,29,C.teal);
    // Two token-row representations converge into the one shared sentence vector.
    // Scroll controls the averaging step; reversing scroll separates the rows again.
    [{x:235,name:'h_1',color:blue},{x:405,name:'h_2',color:rust}].forEach(({x,name,color})=>{
      out+=rect(x-65,280,130,54,'#fff',color,4,'stroke-width="1.5"')
        +m(name,x,307,118,48,30,color)
        +arrow(x,278,320,246);
      if(p>=.2&&p<=.7){
        const mx=lerp(x,320,mix),my=lerp(278,246,mix);
        out+=rect(mx-26,my-5,52,10,color,'none',2,`opacity="${1-mix*.45}"`);
      }
    });
    out+=arrow(320,374,235,339)+arrow(320,374,405,339)
      +rect(150,374,340,72,'#fff',C.blue,5,'stroke-width="1.5"')
      +text('Attention-only encoder',320,401,26,C.blue)
      +m('H=F_{\\theta}(X)',320,430,320,45,28,C.blue)
      +arrow(320,486,320,452)
      +m('X=E+P',320,507,330,47,31,C.blue)
      +text('Token + position embeddings',320,537,21,C.muted);
    // The outgoing pooled vector feeds the same readout for either token order.
    if(p>.7){const q=ease((p-.7)/.3);out+=rect(294,lerp(151,112,q),52,10,C.teal,'none',2);}
    return out;
  }
  function identities(t) {
    const p=ease(t),sy=lerp(150,300,p),hy=lerp(300,150,p);
    let out=text('Before adding position',320,20,20,C.muted);
    out+=text('If attention leaves the token rows unchanged,',320,55,25,C.ink);
    out+=text('mean pooling gives the same vector.',320,93,27,C.ink);
    out+=icon('socks',98,sy,80)+m('[1\\;0]',220,sy,190,55,32,blue);
    out+=icon('shoes',98,hy,80)+m('[0\\;1]',220,hy,190,55,32,rust);
    out+=`<path d="M310 150Q375 150 412 225 M310 300Q375 300 412 225" fill="none" stroke="${C.rule}" stroke-width="2"/>`;
    out+=m('[\\tfrac12\\;\\tfrac12]',495,225,230,90,32,C.ink)+text('same mean',495,300,23,C.muted);
    out+=m('\\tfrac12\\bigl([1\\;0]+[0\\;1]\\bigr)',320,430,590,70,32,C.blue);
    out+=text('No readout can distinguish identical vectors.',320,490,23,C.muted);
    out+=text('Attention must give the two orders different means.',320,524,22,C.ink);
    return out;
  }
  function positionalRows(t) {
    // Show actual same-shape addition, including every zero. The highlighted
    // entries are computations, not separate column blocks being concatenated.
    const E=forward.X.map(row=>[row[0],row[1],0]);
    const P=forward.X.map(row=>[0,0,row[2]]);
    const phase=t<.32?0:t<.65?1:2;
    const examples=[{i:0,j:0,label:'socks · first coordinate'},
      {i:0,j:2,label:'socks · third coordinate'},
      {i:1,j:2,label:'shoes · third coordinate'}];
    const {i,j,label}=examples[phase];
    const starts=[34,244,454],cw=50,ch=67,top=170;
    let out=text('Rows: socks, then shoes',320,36,23,C.muted);
    const matrices=[{name:'E',label:'token embeddings',data:E,color:blue},
      {name:'P',label:'position vectors',data:P,color:rust},
      {name:'X',label:'their sum',data:forward.X,color:C.teal}];
    matrices.forEach(({name,label,data,color},n)=>{
      const x=starts[n];
      out+=m(name,x+75,84,150,58,35,color);
      out+=text(label,x+75,125,22,C.muted);
      out+=cellMatrix(data,{x,y:top,cw,ch});
      // A matching cell in every matrix makes entrywise addition visible.
      out+=rect(x+j*cw+1,top+i*ch+1,cw-2,ch-2,'none',color,4,'stroke-width="3"');
    });
    out+=m('+',214,237,42,70,34,C.ink)+m('=',424,237,42,70,34,C.ink);
    out+=text('Two rows and three columns in every matrix.',320,356,23,C.muted);
    out+=text(label,320,413,24,C.muted);
    const ev=E[i][j],pv=P[i][j],xv=forward.X[i][j];
    out+=m(`${ev}+${pv<0?'('+pv+')':pv}=${xv}`,320,473,590,76,42,C.ink);
    return out;
  }
  function positionPooling(t) {
    const p=ease(t);
    let out=text('Position is present.',320,35,30,C.ink);
    out+=text('The mean still ties.',320,75,30,C.ink);
    out+=m('X=E+P',320,121,520,56,32,C.teal);
    [{model:forward,x:160,color:blue},{model:reverse,x:480,color:rust}].forEach(({model,x,color})=>{
      const mean=model.X[0].map((_,j)=>model.X.reduce((sum,row)=>sum+row[j],0)/model.X.length);
      out+=text(model.tokens.join(' → '),x,175,26,color);
      out+=cellMatrix(model.X,{x:x-108,y:201,cw:72,ch:68,highlight:2});
      out+=line(x,349,x,385,C.muted,1.5,'marker-end="url(#arrow)"');
      out+=circle(x,lerp(349,379,p),3.5,color);
      out+=m(array([mean.map(value=>value===.5?'\\tfrac12':num(value))]),x,431,280,82,33,color);
    });
    out+=m('=',320,431,40,60,31,C.ink);
    out+=text('Average the rows',320,375,23,C.muted);
    out+=text('The +1 and −1 positions cancel in either order.',320,516,23,C.muted);
    return out;
  }
  function generalMaps(t) {
    const phase=t<.32?0:t<.65?1:2;
    let out=m('\\ell(z)=\\log\\!\\frac{z}{1-z},\\qquad 0<a,b<1',320,43,620,65,29,C.ink);
    if(phase===0){
      out+=m('Q=XW_Q,\\qquad K=XW_K',320,112,620,52,30,C.ink);
      out+=m('W_Q='+array([['\\ell(a)'],['\\ell(b)'],[0]]),170,245,290,210,32,blue);
      out+=m('W_K='+array([[1],[0],[0]]),470,245,290,210,32,rust);
      out+=text('read token identity',320,408,25,C.ink);
      out+=text('zero weight on the position coordinate',320,456,24,C.muted);
    } else if(phase===1){
      out+=text('Socks first: compute queries and keys',320,112,25,C.muted);
      out+=m('Q='+array([['\\ell(a)'],['\\ell(b)']]),170,213,290,145,32,blue);
      out+=m('K='+array([[1],[0]]),470,213,290,145,32,rust);
      out+=m('QK^{\\mathsf T}='+array([['\\ell(a)',0],['\\ell(b)',0]]),320,403,590,150,33,C.ink);
    } else {
      out+=m('\\operatorname{softmax}([\\ell(a)\\;0])=[a\\;1-a]',320,144,620,78,28,C.ink);
      out+=m('\\operatorname{softmax}([\\ell(b)\\;0])=[b\\;1-b]',320,227,620,78,28,C.ink);
      out+=m('A(X)='+array([['a','1-a'],['b','1-b']]),320,377,590,150,34,C.teal);
      out+=text('These maps can realize every interior choice.',320,506,23,C.muted);
    }
    return out;
  }
  function queriesKeys(t) {
    let out=m('Q=XW_Q',172,81,290,60,36,blue);
    out+=m('K=XW_K',478,81,290,60,36,rust);
    out+=m('W_Q='+array([[0],[1],[0]]),172,198,280,160,29,blue);
    out+=m('W_K='+array([['\\log 3'],[0],[0]]),478,198,290,160,29,rust);
    out+=text('query reads “is shoes”',172,350,23,blue)+text('key reads “is socks”',478,350,23,rust);
    out+=svgGroup(m('Q='+array(forward.Q),172,423,270,124,32,blue)+m('K='+array([['\\log 3'],[0]]),478,423,290,124,32,rust),ease(t));
    return out;
  }
  function matching(t) {
    const p=ease(t);
    let out=icon('shoes',104,248,115)+text('shoes',104,347,27,rust)+m('q_2=1',104,402,180,60,30,rust);
    out+=icon('socks',510,125,100)+text('socks',510,207,25,blue)+m('k_1=\\log 3',510,259,230,55,28,blue);
    out+=icon('shoes',510,344,100)+text('shoes',510,423,25,rust)+m('k_2=0',510,470,210,55,28,rust);
    const paths=[{y:146,score:'1\\cdot\\log 3=\\log 3',color:blue},{y:345,score:'1\\cdot0=0',color:rust}];
    paths.forEach(({y,score,color},i)=>{
      out+=`<path d="M175 245C290 245 300 ${y} 429 ${y}" fill="none" stroke="${color}" stroke-width="${i===0?4:2}" opacity=".55"/>`;
      const dotx=lerp(175,429,p),doty=lerp(245,y,p);
      out+=circle(dotx,doty,6,color);
      out+=rect(213,y-45,200,52,'#fff')+m(score,313,y-18,220,62,26,color);
    });
    out+=text('destination query',112,63,22,C.muted)+text('source keys',509,63,22,C.muted);
    return out;
  }
  function softmax(t) {
    const phase=t<.32?0:t<.65?1:2;
    const values=phase===0?[Math.log(3),0]:phase===1?[3,1]:[.75,.25];
    const labels=phase===0?['\\log 3','0']:phase===1?['3','1']:['\\tfrac34','\\tfrac14'];
    const max=phase===0?1.2:phase===1?4:1;
    const phaseTitles=['1. Compare scores.','2. Exponentiate.','3. Divide by the total.'];
    let out=text(phaseTitles[phase],320,60,27,C.muted);
    [175,465].forEach((x,i)=>{
      const h=values[i]/max*210;
      out+=rect(x-57,350-h,114,h,i===0?blue:rust,'none',5);
      out+=m(labels[i],x,350-h-34,160,55,35,i===0?blue:rust);
      out+=text(i===0?'socks':'shoes',x,395,27,i===0?blue:rust);
    });
    out+=line(76,350,564,350,C.rule,1.5);
    out+=m(phase===0?'s_2=[\\log 3\\;0]':phase===1?'[e^{\\log3}\\;e^0]=[3\\;1]':'a_{21}=\\frac3{3+1},\\quad a_{22}=\\frac1{3+1}',320,473,615,76,phase===2?29:31,C.blue);
    return out;
  }
  function allAttention(t) {
    let out=text('Source columns',386,42,24,C.muted);
    out+=text('Destination',116,97,22,C.muted)+text('rows',116,126,22,C.muted);
    out+=text('socks',302,103,27,blue)+text('shoes',436,103,27,rust);
    out+=cellMatrix(forward.A,{x:236,y:141,cw:132,ch:105,rowTokens:forward.tokens,heat:true,reveal:clamp(t*1.6)});
    out+=m('A',367,405,180,60,36,C.blue);
    out+=m('AX='+array(forward.AX),320,480,600,90,29,C.ink);
    return out;
  }
  function carryPosition(t) {
    let out=text('Input rows',167,71,24,C.muted)+text('Values to carry',505,71,24,C.muted);
    out+=m('X',166,123,110,55,32,C.blue)+cellMatrix(forward.X,{x:47,y:171,cw:76,ch:92,highlight:2});
    out+=m('W_V='+array([[0],[0],[1]]),365,249,190,180,26,C.teal);
    out+=m('V',520,123,110,55,32,C.teal)+cellMatrix(forward.V,{x:473,y:171,cw:92,ch:92,reveal:clamp(t*1.6)});
    out+=m('V=XW_V='+array(forward.V),320,451,590,110,34,C.teal);
    return out;
  }
  function weightedValues(t) {
    const p=ease(t);
    let out=text('source values',113,50,23,C.muted)+text('destination outputs',491,50,23,C.muted);
    const ys=[171,343],xs=128,xt=492;
    forward.tokens.forEach((token,j)=>{
      out+=icon(token,xs,ys[j]-30,70)+text(token,xs,ys[j]+30,25,identityColor(token));
      out+=m(`v_${j+1}=${forward.V[j][0]>0?'+1':'-1'}`,xs,ys[j]+79,190,55,29,identityColor(token));
    });
    for(let i=0;i<2;i++)for(let j=0;j<2;j++){
      const w=forward.A[i][j],sy=ys[j],ty=ys[i];
      out+=`<path d="M200 ${sy}C305 ${sy} 335 ${ty} 414 ${ty}" fill="none" stroke="${identityColor(forward.tokens[j])}" stroke-width="${2+8*w}" opacity="${i===1?.65:.23}"/>`;
      const x=lerp(200,414,p),y=lerp(sy,ty,p);
      out+=circle(x,y,3+5*w,identityColor(forward.tokens[j]),`opacity="${i===1?1:.5}"`);
    }
    out+=rect(253,274,98,44,'#fff')+m('\\tfrac34',302,297,90,60,29,blue);
    out+=rect(253,354,98,44,'#fff')+m('\\tfrac14',302,377,90,60,29,rust);
    out+=text('socks',xt,ys[0]-39,26,blue)+text('shoes',xt,ys[1]-39,26,rust);
    out+=m('u_1=0',xt,ys[0]+7,230,65,34,blue)+m('u_2=\\tfrac12',xt,ys[1]+7,230,65,34,rust);
    out+=m('\\tfrac34(+1)+\\tfrac14(-1)=\\tfrac12',320,503,620,65,30,rust);
    return out;
  }
  function prediction(t) {
    let out=text('Both destination rows contribute.',320,54,25,C.muted);
    out+=cellMatrix(forward.U,{x:92,y:139,cw:100,ch:98})+m('U',142,102,100,50,35,C.blue);
    out+=line(223,236,303,236,C.muted,1.5,'marker-end="url(#arrow)"');
    out+=m('\\bar u=\\tfrac14',393,235,240,90,35,C.teal)+text('average the two rows',393,307,23,C.muted);
    out+=svgGroup(m('\\hat y=2\\bar u+\\tfrac12=1',320,416,600,92,38,C.blue),ease(t));
    out+=text('The task score matches the socks-first target.',320,501,23,C.muted);
    return out;
  }
  function swapped(t) {
    const p=ease(t),done=p>.9;
    let out=text('Change only the order.',320,47,25,C.muted);
    const sx=lerp(175,465,p),hx=lerp(465,175,p),y=147;
    out+=icon('socks',sx,y-43*Math.sin(Math.PI*p),86)+icon('shoes',hx,y+43*Math.sin(Math.PI*p),86);
    out+=text('first',175,240,24,C.muted)+text('second',465,240,24,C.muted);
    out+=m('p_1=+1',175,285,190,50,29,blue)+m('p_2=-1',465,285,190,50,29,rust);
    if(done){
      out+=m('U='+array(reverse.U),170,384,290,128,33,C.rust);
      out+=m('\\hat y=2(-\\tfrac14)+\\tfrac12=0',432,402,390,110,28,C.rust);
    } else {
      out+=text('Queries and keys stay tied to identity.',320,380,24,C.muted);
      out+=text('Values stay tied to position.',320,428,24,C.muted);
    }
    out+=text('The maps and the final scoring rule are unchanged.',320,510,23,C.muted);
    return out;
  }
  function ablations(t) {
    const uniformStage=t>.5;
    const model=uniformStage?uniform:noPosition;
    let out=text(uniformStage?'Keep positions, but average uniformly.':'Remove the position feature.',320,57,25,C.muted);
    out+=icon('socks',175,155,90)+icon('shoes',465,155,90);
    out+=m(uniformStage?'A='+array(uniform.A):'V='+array(noPosition.V),320,304,590,145,33,C.muted);
    out+=m(`\\hat y=${num(model.prediction)}`,320,441,420,70,38,C.rust);
    out+=text('Both orders now get the same score.',320,509,25,C.muted);
    return out;
  }
  function patternComparison(t,balanced=false) {
    const cases=balanced
      ? [{a:1,b:0,name:'Identity: keep each row'},
         {a:.5,b:.5,name:'Uniform: average both sources'},
         {a:0,b:1,name:'Swap: exchange the rows'},
         {a:.8,b:.2,name:'Selective, but balanced overall'}]
      : [{a:.5,b:.75,name:'One valid choice'},
         {a:.75,b:.75,name:'Identical rows can work too'},
         {a:.25,b:.25,name:'Favoring shoes can also work'}];
    const choice=cases[Math.min(cases.length-1,Math.floor(t*cases.length))];
    const model=socksPattern(choice.a,choice.b);
    const backward=socksPattern(choice.a,choice.b,{reverse:true});
    let out=text(choice.name,320,36,26,C.ink);
    out+=text('Socks-first attention',320,76,22,C.muted);
    out+=text('socks',289,116,24,blue)+text('shoes',423,116,24,rust);
    out+=cellMatrix(model.A,{x:222,y:135,cw:134,ch:65,rowTokens:['socks','shoes'],heat:true});
    out+=text('column totals',167,304,21,C.muted,'end');
    out+=m(num(model.columnSums[0]),289,297,110,48,30,blue);
    out+=m(num(model.columnSums[1]),423,297,110,48,30,rust);
    out+=line(222,276,490,276,C.rule,1);
    out+=text('socks first',172,355,23,blue)+text('shoes first',468,355,23,rust);
    out+=m(`\\bar u=${num(model.pooled)}`,172,394,270,56,32,blue);
    out+=m(`\\bar u=${num(backward.pooled)}`,468,394,270,56,32,rust);
    if(balanced){
      out+=text('The pooled vectors are identical.',320,458,25,C.ink);
      out+=text('No readout can separate them.',320,501,25,C.ink);
    } else {
      out+=m(`\\hat y=${num(model.coefficient)}\\bar u+\\tfrac12`,320,458,600,64,33,C.teal);
      out+=m('\\hat y=1',172,518,260,52,30,blue)+m('\\hat y=0',468,518,260,52,30,rust);
    }
    return out;
  }
  return [
    {part:'01 · Why order matters',label:'Begin with a small task',title:'Socks before shoes.',caption:'The target is one for “socks, shoes” and zero for the reversed order. The items are identical; their order changes the target.',equation:'[\\text{socks},\\text{shoes}]\\;\\longmapsto\\;1',detail:'This is a deliberately small construction. We will choose every weight and compute every output; nothing here is a claim about a pretrained model.',visual:'Scroll to exchange the two items while their positions stay fixed.',stage:stage("The target is 1 for socks before shoes and 0 for shoes before socks."),draw:task},
    {id:'socks-architecture',viewBox:'110 0 420 550',part:'01 · Why order matters',label:'',title:'Fix a simplified model.',
      caption:'To keep the example simple, we choose the embeddings and value map by hand. Attention weights ignore position: shoes gives socks the same weight in either order. Values carry only position. A general transformer can use both token and positional information in both operations. We leave the attention weights symbolic for now.',
      equation:'H=F_{\\theta}(X),\\qquad r=\\tfrac12(h_1+h_2),\\qquad\\hat y=b+r\\beta',
      detail:'This is a deliberately restricted construction, not a fully general transformer. We choose the token and position embeddings, set the value width to one, and fix the value map to extract only position. We also restrict query/key matching to depend only on the identities of the reading and source tokens, without yet choosing numerical attention weights. For example, shoes can give the same weight to socks in either order. This does not mean that tokens attend only to identical tokens: all four token pairs remain possible. The attention-only encoder has one head, with no MLP or normalization. Its output H has one row per token; only their mean r reaches the prediction head. We later choose an output map and a linear readout to complete a successful solution. The head regresses directly on targets 1 and 0, so its output is a score rather than a calibrated probability. All chosen parameters and the readout are shared across both orders. We first derive which mixtures preserve order within these restrictions, then construct query/key maps that realize them and complete the same prediction through the residual stream. In a standard transformer, embeddings and projection maps can be learned jointly; values can carry several features, and matching can use position and contextual features as well as token identity. Learned parameters are still held fixed during inference.',
      visual:'Read upward: chosen token-plus-position rows, a single attention-only block, transformed token rows, mean pooling, and a linear regression head.',
      stage:{...stage('To keep the example simple, we choose the embeddings and value map by hand. Attention weights ignore position: shoes gives socks the same weight in either order. Values carry only position. A general transformer can use both token and positional information in both operations. We leave the attention weights symbolic for now.'),detail:'One attention head, mean pooling, and a linear readout; no MLP or normalization.'},draw:architecture},
    {id:'socks-lookup-pooling',part:'01 · Why order matters',label:'Averaging loses the distinction',title:'Leaving the embeddings unchanged cannot work.',caption:'If the attention encoder returns its input rows unchanged, mean pooling gives the same vector for both orders. The shared prediction head must then return the same score.',equation:'\\tfrac12\\bigl([1\\;0]+[0\\;1]\\bigr)=[\\tfrac12\\;\\tfrac12]',detail:'First consider the lookup embeddings, before adding position. If the encoder returns these rows unchanged, their mean erases the order information needed by the target. In this attention-only construction, attention must transform the representations so order survives pooling. Merely changing the rows is not enough: their pooled representation must differ between the two orders.',visual:'The row vectors move with the tokens, but their mean stays fixed.',stage:stage("Unchanged embeddings give the same mean and therefore the same prediction; here, attention must make order survive pooling."),draw:identities},
    {part:'01 · Why order matters',label:'',title:'Let’s take one simple route.',caption:'Position vectors can be learned and added to token embeddings of the same width. Here, we choose fixed vectors that use the third coordinate.',equation:'X=E+P',detail:'Add matching entries. <span data-math="E"></span>, <span data-math="P"></span>, and <span data-math="X"></span> all have two rows and three columns. From here on, <span data-math="X"></span> includes position.',visual:'We’ll use this choice for the rest of the socks-and-shoes example.',stage:stage("Add fixed position vectors to embeddings of the same width; here position uses the third coordinate."),draw:positionalRows,discretePhases:true},
    {id:'socks-position-pooling',part:'01 · Why order matters',label:'Position alone does not survive averaging',title:'Position is present. The mean still ties.',caption:'These are the complete token-plus-position matrices for both orders. Their rows differ, but averaging still gives the same vector: one half, one half, zero.',equation:'\\operatorname{mean}(X)=[\\tfrac12\\;\\tfrac12\\;0]',detail:'The token coordinates average to one half each, while the position coordinates +1 and −1 cancel. A readout of this mean cannot separate the orders. The transformer must first change the representations so order survives pooling.',visual:'Both complete X = E + P matrices are shown side by side. Their equal means appear beneath them.',stage:stage("The position coordinates cancel, so the representations must change before mean pooling."),draw:positionPooling},
    ...createGeneralSocksScenes({m,text,line,rect,circle,C,ease,lerp,clamp,num}),
    {id:'socks-balanced-exception',part:'02 · Which attention weights work',label:'Identity is only one failure case',title:'Equal column totals erase the signal.',caption:'Mean pooling cancels the position information when the two sources receive equal total attention. This is the entire exception in our two-token construction.',equation:'a+b=1\\;\\Longrightarrow\\;\\bar u=0',detail:'The rows already sum to one. When the columns also sum to one, A is doubly stochastic. Identity and a pure swap are limiting cases of unmasked softmax.',visual:'Identity, swapping, uniform averaging, and balanced selective mixing all have column totals 1 and 1.',stage:stage("Equal column totals cancel the pooled position signal; identity and pure swapping are limiting softmax cases.",true),draw:t=>patternComparison(t,true),discretePhases:true},
    {id:'socks-many-solutions',part:'02 · Which attention weights work',label:'The exact weights are not special',title:'Many attention patterns work in this example.',caption:'Unequal column totals preserve an order signal. A suitable linear readout can then recover the two target scores.',equation:'\\hat y=\\tfrac12+\\frac{\\bar u}{2(a+b-1)}',detail:'Keep values tied to position and matching tied to token identity. Reversing the tokens swaps both rows and columns of A. Each pattern has a readout shared by both orders: its denominator uses the chosen socks-first a and b and remains fixed when the order reverses. A different pattern can require a different readout.',visual:'Scroll through three different attention patterns. Even identical attention rows can preserve order.',reading:`<p>${identifiabilityNote}</p>`,stage:{...stage("With identity-based matching and position values, unequal column totals work with a suitable readout shared by both orders.",true),detail:identifiabilityNote},draw:t=>patternComparison(t),discretePhases:true},
    {id:'socks-general-maps',part:'03 · From weights to learned maps',label:'',title:'Which learned maps can produce these weights?',caption:'Every strictly positive two-token attention matrix has an identity-based query/key realization. The successful ones also satisfy a + b ≠ 1.',equation:'Q=XW_Q,\\qquad K=XW_K',detail:'Let ℓ(z) = log(z/(1−z)). Choose W_Q = [ℓ(a), ℓ(b), 0]ᵀ and W_K = [1, 0, 0]ᵀ with one query/key feature. These maps ignore the position coordinate, so swapping token identities swaps both axes of A. Row softmax maps the score rows [ℓ(a), 0] and [ℓ(b), 0] to the desired weights. Thus for our position-value and mean-pooling construction, any interior a,b with a+b≠1 admits a shared linear head that fits both targets. Exact zero and one weights are limiting cases. These W matrices are one factorization; multiplying W_Q by a nonzero scalar and dividing W_K by that scalar preserves the scores and A.',visual:'Scroll from shared query/key maps to score rows and the general attention matrix.',stage:stage('Now solve backward: find shared maps that produce any chosen interior a and b.'),draw:generalMaps,discretePhases:true},
    {id:'socks-concrete-qk',part:'03 · One concrete realization',label:'Choose two feature maps',title:'Now choose one valid solution.',caption:'Take a = 1/2 and b = 3/4: the column totals differ, so this matrix works. These shared query/key maps realize that choice.',equation:'Q=XW_Q,\\qquad K=XW_K',detail:'The width <span data-math="d_k"></span> is an architecture choice; training learns the entries of the shared maps. Here the chosen factor <span data-math="\\log 3"></span> gives socks three times the weight of shoes. Both maps have shape 3 × 1; Q and K have shape 2 × 1.',visual:'Three input features, two token rows, and one feature per query/key.',stage:stage("Choose a = 1/2 and b = 3/4. These shared maps realize one matrix that passes our condition."),draw:queriesKeys},
    {part:'03 · One concrete realization',label:'The shoes query compares both sources',title:'Compare the query with each key.',caption:'The shoes query is one. Its score against socks is log three; its score against shoes is zero.',equation:'s_{ij}=q_i k_j',detail:'The query/key dimension is one, so division by its square root changes nothing. No causal mask is used here.',visual:'The query belongs to the destination; each key belongs to a possible source.',stage:stage("With dₖ = 1 and no causal mask, each score is simply query times key."),draw:matching},
    {part:'03 · One concrete realization',label:'Turn scores into weights',title:'Three parts socks, one part shoes.',caption:'Exponentiating the two scores gives three and one. Dividing by their total gives the shoes row weights of three quarters and one quarter.',equation:'\\operatorname{softmax}([\\log3\\;0])=[\\tfrac34\\;\\tfrac14]',detail:'The weights sum to one. They describe how much the shoes destination reads from each source.',visual:'The scroll shows exact scores, exponentials, and normalized weights in turn.',stage:stage("Exponentiate the scores, then divide by their total to obtain weights that sum to one."),draw:softmax,discretePhases:true},
    {part:'03 · One concrete realization',label:'Now include the socks destination',title:'Every destination gets a row.',caption:'The socks query is zero, so its scores tie and its weights are equal. Stack both distributions into the attention matrix.',equation:'A='+array([['\\tfrac12','\\tfrac12'],['\\tfrac34','\\tfrac14']]),detail:'Row <span data-math="i"></span> is the token doing the attending; column <span data-math="j"></span> is the token it reads from. Read across a row for that token’s weights. Multiplication from the left mixes input rows.',visual:'The full-row mixture is AX; the next step chooses which feature to carry.',stage:stage("The socks query is zero, so its two scores tie and its weights are equal."),draw:allAttention},
    {part:'03 · One concrete realization',label:'Choose what the sources contribute',title:'Carry the position as the value.',caption:'The key identifies which source is socks. The value tells us where that source occurred. Choose a value map that carries only the position coordinate.',equation:'V=XW_V',detail:'Our source preference follows identity, while the information being mixed is position. The same input row supplies both through different maps.',visual:'The attention weights stay fixed while the value map selects the carried feature.',stage:stage("Keys identify socks; values carry its position."),draw:carryPosition},
    {part:'03 · One concrete realization',label:'Apply the weighted sum',title:'Shoes receives a trace of where socks was.',caption:'The socks destination averages the two positions to zero. The shoes destination puts more weight on socks and receives one half.',equation:'U=AV',detail:'Each destination row is a weighted sum of source values: <span data-math="u_i=\\sum_j a_{ij}v_j"></span>. Row i reads from column j.',visual:'The highlighted calculation is the shoes destination, which reads 75% from socks.',stage:stage("Each destination receives a weighted sum of source values.",true),draw:weightedValues},
    {part:'04 · Read the task score',label:'A separate, simple readout',title:'Turn the two outputs into one score.',caption:'Average both destination outputs, then apply a fixed scoring rule. For socks before shoes, the resulting prediction is one.',equation:'\\hat y=2\\bar u+\\tfrac12',detail:'This linear regression head fits the binary targets directly; its score is not a calibrated probability. Here we first pool the scalar attention output U. Later, we pool the updated residual rows and recover exactly the same scores.',visual:'Attention gives outputs zero and one half; their average is one quarter.',stage:stage("Mean pooling and the fixed scoring rule form a separate task readout."),draw:prediction},
    {part:'04 · Read the task score',label:'Use exactly the same parameters',title:'Reverse the order. Keep the rule.',caption:'Socks now supplies the value minus one. Shoes still reads mostly from socks, so its output becomes minus one half and the final prediction becomes zero.',equation:'\\hat y=0',detail:'Queries and keys move with token identity. The position values remain attached to the first and second slots.',visual:'Only the token order changes; all projection maps and the scoring rule remain fixed.',stage:stage("Queries and keys follow identity; values follow position; all parameters stay fixed."),draw:swapped},
    {part:'04 · Read the task score',label:'What makes the distinction possible',title:'We need position and selective mixing.',caption:'Remove position, or make both attention rows uniform, and the two orders collapse to the same prediction. The useful signal needs both ingredients.',equation:'\\hat y=\\tfrac12\\quad\\text{for both orders}',detail:'This construction demonstrates how attention can move information that makes order distinguishable. It does not imply that every learned head follows this rule.',visual:'Scroll to compare removing position with replacing attention by uniform weights.',stage:stage("In this construction, removing position or imposing uniform attention erases the order signal."),draw:ablations,discretePhases:true},
  ];
}
