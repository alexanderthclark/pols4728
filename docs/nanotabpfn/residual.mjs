const residualC={ink:'#242424',muted:'#606060',blue:'#234e70',rule:'#d8d8d8',pale:'#edf3f7'};
const residualEscape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const residualText=(x,y,s,size=23,color=residualC.ink,anchor='middle')=>`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="${anchor}">${residualEscape(s)}</text>`;
const residualMath=(x,y,w,h,formula,size=28,color=residualC.ink)=>`<foreignObject x="${x}" y="${y}" width="${w}" height="${h}"><div xmlns="http://www.w3.org/1999/xhtml" class="residual-math" style="font-size:${size}px;color:${color};text-align:center;line-height:1.2">${katex.renderToString(formula,{throwOnError:true,trust:false,strict:'error',displayMode:true})}</div></foreignObject>`;

function attentionProduct(){
 let s=residualText(450,35,'One column · after within-row attention',23,residualC.muted);
 s+=residualMath(30,66,840,72,String.raw`V_h=X_{\mathrm{ctx}}W_V^{(h)}+\mathbf 1 b_V^{(h)}`,30);
 s+=residualText(450,165,'16 context embeddings → 16 value vectors',23,residualC.muted);
 s+=residualMath(35,235,830,125,String.raw`\underbrace{A_h}_{20\times16}\;\underbrace{V_h}_{16\times24}=\underbrace{H_h}_{20\times24}`,32,residualC.blue);
 s+=`<rect x="70" y="405" width="760" height="175" rx="6" fill="${residualC.pale}" stroke="none"/>`;
 s+=residualText(450,443,'For one selected cell',23,residualC.blue);
 s+=residualMath(100,461,700,86,String.raw`\boldsymbol h_i^{(h)}=\sum_{j=1}^{16}a_{ij}^{(h)}\boldsymbol v_j^{(h)}`,29,residualC.blue);
 s+=residualText(450,569,'One head produces 24 coordinates for this cell.',22,residualC.blue);
 return s;
}

function residualBlock(){
 let s=residualMath(160,0,580,55,String.raw`Z,\ Z_f,\ Z_r,\ Z_{\mathrm{next}}\in\mathbb R^{20\times3\times96}`,23,residualC.muted);
 const steps=[
  ['Across columns · per row',String.raw`Z_f=\operatorname{LN}_1\!\left(Z+\mathcal M_{\mathrm{columns}}(Z)\right)`,String.raw`A_h\in\mathbb R^{3\times3},\qquad V_h\in\mathbb R^{3\times24}`],
  ['Across rows · per column',String.raw`Z_r=\operatorname{LN}_2\!\left(Z_f+\mathcal M_{\mathrm{rows}}(Z_f)\right)`,String.raw`A_h\in\mathbb R^{20\times16},\qquad V_h\in\mathbb R^{16\times24}`],
  ['Cellwise feedforward',String.raw`Z_{\mathrm{next}}=\operatorname{LN}_3\!\left(Z_r+\operatorname{MLP}(Z_r)\right)`]
 ];
 steps.forEach(([label,formula,dimensions],i)=>{
  const y=65+i*137;
  s+=residualText(450,y,label,22,residualC.muted);
  s+=residualMath(35,y+12,830,75,formula,29);
  if(dimensions)s+=residualMath(100,y+77,700,46,dimensions,21,residualC.muted);
 });
 s+=`<line x1="110" y1="431" x2="790" y2="431" stroke="${residualC.rule}" stroke-width="1"/>`;
 s+=residualText(450,468,'Concatenate four heads, then project.',22,residualC.muted);
 s+=residualMath(35,482,830,94,String.raw`\mathcal M=[H_1\mid H_2\mid H_3\mid H_4]\underbrace{W_O}_{96\times96}+b_O,\qquad H_h=A_hV_h`,25,residualC.blue);
 s+=residualText(450,581,'Separate parameters in each module · MLP: 96 → 192 → 96',21,residualC.muted);
 return s;
}

export function renderResidual(view){
 const views={attentionProduct,residualBlock};
 if(!views[view])throw new Error(`Unknown residual-stream view: ${view}`);
 return views[view]();
}
