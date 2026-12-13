// Course colors follow design/tokens.json. SVG geometry is computed in viewBox units.
export const C = Object.freeze({ink:'#242424',blue:'#234E70',rust:'#A54F32',teal:'#007F73',purple:'#7B4F9D',ochre:'#9B6A00',sky:'#26799D',muted:'#606060',rule:'#767676',light:'#E7E7E3',paper:'#FFFFFF'});
export const clamp = (v,a=0,b=1) => Math.max(a,Math.min(b,v));
export const lerp = (a,b,t) => a+(b-a)*t;
export const ease = t => (t=clamp(t))*t*(3-2*t);
export const num = (v,d=2) => Math.abs(v)<10**(-d)/2 ? '0' : String(Number(v.toFixed(d)));
export const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const mathCache = new Map();
export function tex(source,displayMode=false) {
  const key = `${displayMode}:${source}`;
  if (!mathCache.has(key)) {
    if (mathCache.size>1000) mathCache.clear();
    if (!globalThis.katex) return `<span class="math-fallback">${esc(source)}</span>`;
    mathCache.set(key,globalThis.katex.renderToString(source,{displayMode,throwOnError:true,strict:'error',output:'htmlAndMathml'}));
  }
  return mathCache.get(key);
}
export const m = (s,x,y,w=180,h=48,size=24,color=C.ink) => `<foreignObject x="${x-w/2}" y="${y-h/2}" width="${w}" height="${h}"><div xmlns="http://www.w3.org/1999/xhtml" class="mathbox" style="font-size:${size}px;color:${color}">${tex(s)}</div></foreignObject>`;
export const text = (s,x,y,size=22,color=C.ink,anchor='middle',extra='') => `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${anchor}" ${extra}>${esc(s)}</text>`;
export const line = (x1,y1,x2,y2,color=C.rule,width=1.5,extra='') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" ${extra}/>`;
export const rect = (x,y,w,h,fill=C.paper,stroke='none',rx=0,extra='') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" rx="${rx}" ${extra}/>`;
export const circle = (x,y,r,fill=C.paper,extra='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" ${extra}/>`;
export function arrow(x1,y1,x2,y2,color=C.ink,width=2.5,extra='') {
  const a=Math.atan2(y2-y1,x2-x1), size=8;
  const backX=x2-size*Math.cos(a),backY=y2-size*Math.sin(a);
  return line(x1,y1,backX,backY,color,width,extra)+`<path d="M ${backX+size*.45*Math.sin(a)} ${backY-size*.45*Math.cos(a)} L ${x2} ${y2} L ${backX-size*.45*Math.sin(a)} ${backY+size*.45*Math.cos(a)}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
}
export const group = (markup,opacity=1,transform='') => `<g opacity="${clamp(opacity)}"${transform?` transform="${transform}"`:''}>${markup}</g>`;
export function axes(cx,cy,extent=125) {
  return line(cx-extent,cy,cx+extent,cy,C.light,1.5)+line(cx,cy-extent,cx,cy+extent,C.light,1.5);
}
