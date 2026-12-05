// Word-sense intuition. Symbols and routes are schematic, not model measurements.
export const DESERT_EXAMPLES = Object.freeze([
  Object.freeze({
    text: 'The jury was concerned with moral desert and not the laws.',
    reading: 'What someone deserves',
  }),
  Object.freeze({
    text: 'The upper west side is a taco bell desert.',
    reading: 'A place where something is scarce',
  }),
]);

export function createIntuitionScenes({m, line, rect, C}) {
  const {blue, teal, rust, ink, muted, rule} = C;
  const clamp = t => Math.max(0, Math.min(1, t));
  const ease = t => { const p=clamp(t); return p*p*(3-2*p); };
  const lerp = (a,b,t) => a+(b-a)*t;
  const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const label = (s,x,y,size=25,color=ink,anchor='middle') => `<text x="${x}" y="${y}" text-anchor="${anchor}" style="font-size:${size}px;fill:${color}">${esc(s)}</text>`;
  const math = (s,x,y,w=250,h=55,size=30,color=blue) => m(s,x,y,w,h,size,color);
  const box = (x,y,w,h,color=rule,fill='#fff',width=1.5) => rect(x,y,w,h,fill,color,5,`stroke-width="${width}"`);
  const dot = (x,y,color=blue) => `<circle cx="${x}" cy="${y}" r="5" fill="${color}"/>`;
  const fade = (t,s) => `<g opacity="${clamp(t)}">${s}</g>`;
  const path = (points,color=blue,width=2,head=true) => {
    let out=`<path d="${points.map(([x,y],i)=>`${i?'L':'M'}${x} ${y}`).join('')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
    if(head){
      const [x,y]=points.at(-1),[px,py]=points.at(-2),d=Math.hypot(x-px,y-py),ux=(x-px)/d,uy=(y-py)/d;
      out+=`<path d="M${x-8*ux+4*uy} ${y-8*uy-4*ux}L${x} ${y}L${x-8*ux-4*uy} ${y-8*uy+4*ux}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round"/>`;
    }
    return out;
  };
  function pointOnPath(points,t) {
    const lengths=points.slice(1).map(([x,y],i)=>Math.hypot(x-points[i][0],y-points[i][1]));
    let distance=clamp(t)*lengths.reduce((a,b)=>a+b,0);
    for(let i=0;i<lengths.length;i++){
      if(distance<=lengths[i]||i===lengths.length-1){const p=distance/lengths[i];return [lerp(points[i][0],points[i+1][0],p),lerp(points[i][1],points[i+1][1],p)];}
      distance-=lengths[i];
    }
  }
  const sentenceLine = (before,after,x,y) => `<text x="${x}" y="${y}" style="font-size:30px;fill:${ink}">${esc(before)}<tspan style="fill:${blue};text-decoration:underline;text-underline-offset:5px">desert</tspan>${esc(after)}</text>`;
  function residualOverview(t) {
    const additions=[
      {y:300,name:'Attention',note:'mix across tokens',color:teal},
      {y:155,name:'MLP',note:'transform each row',color:rust},
    ];
    let out=math('X_1',480,48,180,60,36,blue)
      +path([[480,425],[480,312]],blue,3)
      +path([[480,288],[480,167]],blue,3)
      +path([[480,143],[480,80]],blue,3)
      +label('Residual',552,220,22,blue)+label('stream',552,247,22,blue)
      +math('X_0=SW+P',400,466,450,65,36,blue)
      +label('token lookup + position',400,515,24,muted);
    additions.forEach(({y,name,note,color},i)=>{
      const route=[[480,y+110],[200,y+110],[200,y+81]];
      const write=[[200,y+16],[200,y],[468,y]];
      out+=path(route,color)+box(80,y+16,240,65,color,'#fff')
        +label(name,200,y+45,27,color)+label(note,200,y+69,19,muted)
        +path(write,color)
        +`<circle cx="480" cy="${y}" r="12" fill="#fff" stroke="${color}" stroke-width="2"/>`
        +line(474,y,486,y,color,2)+line(480,y-6,480,y+6,color,2);
      const phase=clamp(t*2-i),points=phase<.5?route:write;
      if(phase>0&&phase<1)out+=dot(...pointOnPath(points,ease((phase% .5)*2)),color);
    });
    return out+label('Repeat in the next block',250,58,24,muted);
  }
  function sameWord(t) {
    const active=clamp(t)<.5?0:1;
    return `<g aria-label="${esc(DESERT_EXAMPLES[0].text)}">`
      +box(28,57,584,182,active===0?rust:rule,'#fff',active===0?2.4:1.3)
      +label('The jury was concerned with',54,111,30,ink,'start')
      +sentenceLine('moral ',' and not the laws.',54,152)
      +label('What someone deserves',54,208,23,rust,'start')+'</g>'
      +`<g aria-label="${esc(DESERT_EXAMPLES[1].text)}">`
      +box(28,286,584,182,active===1?teal:rule,'#fff',active===1?2.4:1.3)
      +label('The upper west side is',54,340,30,ink,'start')
      +sentenceLine('a taco bell ','.',54,381)
      +label('A place where something is scarce',54,437,23,teal,'start')+'</g>'
      +label('Both uses of “desert” start with the same',320,501,23,muted)
      +label('token ID and lookup embedding.',320,530,23,muted);
  }
  function sharedLookup(t) {
    const routes=[[[160,176],[160,218],[265,258]],[[480,176],[480,218],[375,258]]];
    let out=label('Two occurrences',320,43,27,ink)
      +label('moral desert',160,84,22,rust)+label('taco bell desert',480,84,22,teal)
      +box(85,108,150,68,blue,'#f5f8fb')+label('desert',160,151,29,blue)
      +box(405,108,150,68,blue,'#f5f8fb')+label('desert',480,151,29,blue);
    routes.forEach(route=>{out+=path(route,blue);const [x,y]=pointOnPath(route,clamp(t/.55));out+=dot(x,y,blue);});
    out+=box(218,258,204,95,blue,'#f5f8fb')
      +label('One lookup row',320,289,22,blue)+math('e_{\\mathrm{desert}}',320,326,190,52,34,blue)
      +fade(clamp((t-.35)/.4),path([[268,353],[160,403]],blue)+path([[372,353],[480,403]],blue))
      +fade(clamp((t-.55)/.4),math('e_{\\mathrm{desert}}',160,436,220,55,31,blue)+math('e_{\\mathrm{desert}}',480,436,220,55,31,blue))
      +label('Then add position information.',320,506,24,muted);
    // The shared row is copied into both occurrences as the scroll advances.
    if(t>.55&&t<.95){
      const q=ease((t-.55)/.4);
      out+=dot(lerp(268,160,q),lerp(353,403,q),blue)+dot(lerp(372,480,q),lerp(353,403,q),blue);
    }
    return out;
  }
  // As in the overview, residual states advance from bottom to top.
  function contextUpdates(t) {
    const p=ease(t);
    let out=label('Different context can supply different updates.',320,36,24,ink);
    [
      {x:160,sub:'i',name:'Jury sentence',cue:'jury · moral',color:rust},
      {x:480,sub:'k',name:'Restaurant sentence',cue:'taco · bell',color:teal},
    ].forEach(({x,sub,name,cue,color})=>{
      out+=label(name,x,84,23,color)+label('desert',x,124,28,blue)
        +box(x-75,144,150,108,color,'#fff')+math(`x_${sub}^{(1)}`,x,175,142,50,32,color)
        +label('contextual state',x,239,20,muted)
        +path([[x,395],[x,312]],blue)+path([[x,288],[x,252]],blue)
        +box(x-140,332,120,54,color,'#fff')+label(cue,x-80,367,20,color);
      const route=[[x-80,332],[x-80,300],[x-12,300]];
      out+=path(route,color)+dot(...pointOnPath(route,p),color)
        +`<circle cx="${x}" cy="300" r="12" fill="#fff" stroke="${color}" stroke-width="2"/>`
        +line(x-6,300,x+6,300,color,2)+line(x,294,x,306,color,2)
        +label('context update',x-80,282,17,color)
        +box(x-75,395,150,64,blue,'#f5f8fb')+math(`x_${sub}^{(0)}`,x,427,142,50,31,blue)
        +label('initial state',x,493,22,muted);
    });
    return out;
  }

  function learnedMaps(t,{reducedMotion=false}={}) {
    const active=clamp(t)<.5?0:1;
    let out=label('Attention is recomputed for each input.',320,30,26,ink)
      +box(173,205,294,90,blue,'#fff',2)
      +label('Same learned rule',320,242,26,blue)
      +label('parameters stay fixed',320,273,20,muted);
    [{x:160,sub:'1',name:'Jury sentence',color:rust},
      {x:480,sub:'2',name:'Restaurant sentence',color:teal}].forEach(({x,sub,name,color},i)=>{
      const selected=active===i;
      const route=[[x,151],[x,178],[320,178],[320,205]];
      const write=[[320,295],[320,322],[x,322],[x,354]];
      out+=label(name,x,80,23,color)
        +box(x-80,97,160,54,selected?color:rule,'#fff',selected?2.4:1.3)
        +math(`X_${sub}`,x,124,150,50,32,color)
        +path(route,selected?color:rule,selected?2:1.3)
        +path(write,selected?color:rule,selected?2:1.3)
        +math(`A(X_${sub})`,x,387,260,66,36,selected?color:muted);
      if(selected&&!reducedMotion){
        const local=clamp(t*2-i),points=local<.5?route:write;
        if(local>0&&local<1)out+=dot(...pointOnPath(points,ease((local% .5)*2)),color);
      }
    });
    return out+label('Different inputs can give different attention matrices.',320,458,23,ink)
      +math('A_{ij}(X)\\geq 0,\\qquad\\sum_j A_{ij}(X)=1',320,513,620,62,28,blue);
  }
  function repeatedUpdates(t) {
    const mlp=clamp(t)>=.5,local=mlp?(clamp(t)-.5)*2:clamp(t)*2;
    const color=mlp?rust:teal;
    let out=label(mlp?'MLP: transform each token row separately':'Attention: mix across token positions',320,32,26,color)
      +label('Incoming rows',128,72,22,muted)+label('Updated rows',512,72,22,muted);
    const ys=[115,185,255];
    for(let i=0;i<3;i++)for(let j=0;j<3;j++)if(!mlp||i===j){
      out+=path([[211,ys[j]],[429,ys[i]]],i===j?color:'#b8c4cb',i===j?1.8:1.2);
    }
    const destination=mlp?1:0,source=mlp?1:2;
    out+=dot(lerp(211,429,ease(local)),lerp(ys[source],ys[destination],ease(local)),color);
    ys.forEach((y,i)=>{
      out+=box(45,y-25,166,50,blue,'#f5f8fb')+math(mlp?`x_${i+1}'`:`x_${i+1}`,128,y,154,49,31,blue)
        +box(429,y-25,166,50,color,'#fff')+math(mlp?`x_${i+1}^{\\mathrm{next}}`:`x_${i+1}'`,512,y,154,49,31,color);
    });
    return out+math("X'=X+\\Delta_{\\mathrm{attn}}X",320,348,610,68,33,mlp?muted:teal)
      +label('Add the attention update',320,393,22,mlp?muted:teal)
      +math("X_{\\mathrm{next}}=X'+\\operatorname{MLP}(X')",320,454,620,75,31,mlp?rust:muted)
      +label('Add the row-wise MLP update',320,510,22,mlp?rust:muted);
  }

  // Short stage copy; the complete explanations remain in the reading version.
  const stageCopy={
  "residual-primer": {
    "caption": "Attention mixes token information; the MLP transforms each row, and both add updates to the residual stream.",
    "equation": "",
    "detail": "",
    "visual": ""
  },
  "desert-senses": {
    "caption": "",
    "equation": "",
    "detail": "",
    "visual": ""
  },
  "desert-lookup": {
    "caption": "Treat “desert” as one token: its lookup vector is shared, while position information can differ.",
    "equation": "",
    "detail": "",
    "visual": ""
  },
  "desert-context": {
    "equation": "",
    "visual": ""
  },
  "learned-maps": {
    "title": "",
    "caption": "",
    "equation": "",
    "detail": "",
    "visual": ""
  },
  "repeated-updates": {
    "equation": "",
    "visual": ""
  }
};
  return [
    {id:'residual-primer',part:'Before attention · The residual stream',label:'',title:'Start with the running token vectors.',
      caption:'Each token begins with a lookup embedding and position information. Attention and MLP blocks read these running vectors and add updates.',
      equation:'X_0=SW+P',
      detail:'<span data-math="S"></span> selects tokens with one-hot rows; <span data-math="W"></span> is the learned embedding table; <span data-math="P"></span> adds position information. One block is shown; normalization is omitted.',
      visual:'The residual stream carries token vectors forward while each branch adds an update.',draw:residualOverview},
    {id:'desert-senses',part:'Before attention · Meaning in context',label:'',title:'The same word, used differently.',
      caption:'Both uses of “desert” start with the same token ID and lookup embedding. The lookup vector does not yet include the surrounding words that distinguish the two senses.',
      equation:'X_0=SW+P',
      detail:'Treat “desert” as one token here. Adding position can make the rows different, but does not mix in neighboring words.',
      visual:'Both complete sentences contain desert, with a different intended sense in each.',quotes:DESERT_EXAMPLES,draw:sameWord,discretePhases:true},
    {id:'desert-lookup',part:'Before attention · Meaning in context',label:'',title:'The lookup starts the same way.',
      caption:'The same token ID selects the same learned embedding vector in either sentence. That lookup alone does not select the sense of this occurrence.',
      equation:'e_{\\mathrm{desert}}',
      detail:'Treat “desert” as one token here. The lookup vector is shared; full input rows can differ because position information is added. Models may also normalize or otherwise process those rows.',
      visual:'Both occurrences select one shared lookup row; position information is a separate input.',draw:sharedLookup},
    {id:'desert-context',part:'Before attention · Meaning in context',label:'',title:'Let the context change the representation.',
      caption:'',
      equation:'x_i^{(1)}=x_i^{(0)}+\\Delta x_i',
      detail:'',
      visual:'Context can contribute different updates even when the token lookup vector is shared.',draw:contextUpdates},
    {id:'learned-maps',part:'Before attention · Attention depends on the input',label:'',title:'',
      caption:'The learned rule stays fixed during inference, but the attention matrix is recomputed from the current token representations.',
      equation:'A_{ij}(X)\\geq 0,\\qquad\\sum_j A_{ij}(X)=1',
      detail:'Each row gives one destination’s weights on the source tokens. Different inputs can produce different matrices. We will first ask which matrices solve the ordering task, then construct learned weights that produce them.',
      notation:'<span data-math="T"></span> = token count; <span data-math="d"></span> = residual width; <span data-math="d_k"></span> = query/key width; <span data-math="d_v"></span> = value width.<br><br><span data-math="X,\\Delta X:\\ T\\times d"></span><br><span data-math="W_Q,W_K:\\ d\\times d_k;\\quad Q,K:\\ T\\times d_k"></span><br><span data-math="W_V:\\ d\\times d_v;\\quad V:\\ T\\times d_v"></span><br><span data-math="W_O:\\ d_v\\times d;\\quad A:\\ T\\times T"></span><br><br>In <span data-math="X,Q,K,V,\\Delta X"></span>, rows are token positions and columns are features. In each projection matrix, rows index input features and columns index output features. In <span data-math="A"></span>, row <span data-math="i"></span> attends to column <span data-math="j"></span>.',
      visual:'Two sentence inputs pass through the same learned rule. Their attention matrices can differ even though the parameters stay fixed.',draw:learnedMaps,discretePhases:true},
    {id:'repeated-updates',part:'Before attention · Updating token vectors',label:'',title:'Keep updating the token vectors.',
      caption:'Each token starts with a lookup vector and position information. Attention mixes across positions; the MLP transforms each row separately. Both add updates to the running token representations.',
      equation:"X'=X+\\Delta_{\\mathrm{attn}}X",
      detail:'The full model sums the attention heads’ projected updates. These equations omit normalization and biases.',
      visual:'Attention can connect different token rows. The MLP applies the same function to each row without mixing positions.',draw:repeatedUpdates,discretePhases:true},
  ].map(scene=>({...scene,stage:stageCopy[scene.id]}));
}
