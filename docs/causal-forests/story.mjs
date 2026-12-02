import { drawTreeScene } from './tree-view.mjs';
import { drawForestScene } from './forest-view.mjs';
import { drawCheckerboard } from './checkerboard.mjs';

const $ = selector => document.querySelector(selector);
const clamp = (x, a=0, b=1) => Math.max(a, Math.min(b, x));
const beats = [
  {id:'experiment',chapter:'A simulated experiment',title:'',text:'Randomly offer a canvassing visit. In this first example, only voter ideology changes its effect on intention to vote.',kind:'tree',mode:'truth',figure:'The known treatment-effect surface in the simulated experiment'},
  {id:'sample',chapter:'Build one tree',title:'Honesty',text:'Split each tree’s subsample in two. One part chooses the branches; the other supplies observations for estimating effects after the branches are fixed.',kind:'tree',mode:'sample',figure:'Honesty separates the splitting and estimation samples for this tree'},
  {id:'split',chapter:'Build one tree',title:'Find different treatment effects.',text:'Regress outcome residuals on treatment residuals in the parent node. Its slope estimates the effect. GRF scores cuts by whether the two groups push that slope in different directions.',kind:'tree',mode:'split',figure:'Candidate cuts are scored using gradient signals from the parent residual-on-residual regression',splitNote:true},
  {id:'grow',chapter:'Build one tree',title:'Split within a child.',text:'Repeat the search inside the selected region. Each new branch adds a boundary within that region.',kind:'tree',mode:'grow',figure:'Recursive growth of the actual fitted tree and its feature-space partition'},
  {id:'honesty',chapter:'Build one tree',title:'Route the estimation sample.',text:'Keep the branches fixed. Send each reserved observation through the tree and record which leaf it reaches, together with its treatment and outcome.',kind:'tree',mode:'honesty',figure:'The separate estimation observations are assigned to the fixed leaves'},
  {id:'leaf-effects',chapter:'Use one tree',title:'Estimate an effect in each leaf.',text:'Within each leaf, use only its estimation observations. Regress adjusted outcome on adjusted treatment, with an intercept; the slope is the CATE assigned to every point in that partition.',kind:'tree',mode:'leaf-effects',figure:'The fitted tree assigns an estimated treatment effect to each of its three partitions'},
  {id:'weights',chapter:'Combine the forest',title:'From a tree to a forest.',text:'Predict for a voter at 0.72 with a canvasser at 0.25. This tree gives equal weight to estimation observations in the same leaf and zero elsewhere. A forest combines these weights across many trees.',kind:'tree',mode:'weights',figure:'One tree supplies equal weights within the target leaf and zero weights elsewhere'},
  {id:'forest',chapter:'Combine the forest',title:'Grow different trees.',text:'Grow many trees using random subsamples without replacement, new honesty splits, and randomized candidate covariates at each node. These choices change the partitions and their estimation neighbors.',kind:'forest',mode:'trees',figure:'Three actual fitted trees supply different neighborhoods to the forest'},
  {id:'combine',chapter:'Combine the forest',title:'Average observation weights.',text:'Align the same observations across trees, then average their weights to form one forest neighborhood.',kind:'forest',mode:'combine',figure:'Individual tree weights combine into forest weights'},
  {id:'estimate',chapter:'Combine the forest',title:'Estimate one local effect.',text:'Fit one weighted regression of adjusted outcome on adjusted treatment, with an intercept. Its slope is the CATE.',kind:'forest',mode:'estimate',figure:'The combined forest weights produce the conditional treatment effect'},
  {id:'cate',chapter:'Combine the forest',title:'Move the target.',text:'Changing voter ideology changes the neighborhood and its estimated effect. Compare the fit with the known truth.',kind:'forest',mode:'curve',figure:'Fitted treatment effects compared with the known step function'},
  {id:'checkerboard',chapter:'A hidden interaction',title:'Now alignment matters.',text:'Suppose the visit adds one score point when voter and canvasser share an ideological half, and zero otherwise.',kind:'checker',mode:'truth',figure:'The sharp checkerboard treatment-effect surface',footnote:true},
  {id:'scan-voter',chapter:'A hidden interaction',title:'Try every first cut.',text:'With independent uniform ideologies, every first cut on voter ideology leaves an average effect of one half on each side.',kind:'checker',mode:'scan-x',figure:'Every first voter-ideology split has zero population gain'},
  {id:'scan-canvasser',chapter:'A hidden interaction',title:'The other variable also hides it.',text:'Moving the first cut across canvasser ideology again leaves equal average effects. Neither variable reveals the interaction alone.',kind:'checker',mode:'scan-y',figure:'Every first canvasser-ideology split also has zero population gain'},
  {id:'interaction',chapter:'A hidden interaction',title:'A first cut unlocks the next.',text:'Impose one split for illustration. Within each child, a second split now separates effects of zero and one.',kind:'checker',mode:'recurse',figure:'An imposed first split enables a depth-two tree to represent the interaction'}
];

const plot = $('#plot');
const walk = $('#walk');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const menu = $('.contents');
let data;

document.addEventListener('click', event => {
  if (!menu.contains(event.target) || event.target.closest('.contents a')) menu.open=false;
  if (event.target.closest('a[href="#split-score"]')) $('#split-score').open=true;
});
document.addEventListener('keydown', event => {
  if (event.key==='Escape' && menu.open) { menu.open=false; menu.querySelector('summary').focus(); }
});

async function init() {
  const response=await fetch('toy-fit.json');
  if (!response.ok) throw new Error('Could not load the fitted forest');
  data=await response.json();
  walk.style.setProperty('--steps',beats.length);
  const anchors=beats.map((beat,i)=>{
    const anchor=document.createElement('span');
    anchor.id=beat.id;anchor.className='anchor';anchor.style.top=`calc(${i+.12} * var(--travel))`;
    walk.prepend(anchor);
    const link=document.createElement('a');link.href='#'+beat.id;
    link.title=beat.title||beat.chapter;link.setAttribute('aria-label',link.title);
    $('#beat-links').append(link);return anchor;
  });
  for (const node of document.querySelectorAll('[data-math]')) {
    if (window.katex) window.katex.render(node.dataset.math,node,{throwOnError:true});
    else node.textContent=node.dataset.math;
  }
  $('#fit-audit').textContent='The downloadable fit contains all tree thresholds, estimation memberships, and forest weights used by the lesson. The exported predictions are checked against the forest-weighted covariance divided by the forest-weighted treatment variance.';
  let last=-1,frame=0,stamp='';
  function paint() {
    frame=0;
    const header=$('.mast').getBoundingClientRect().height;
    // Keep fractional viewport units: integer offsetTop values drift across beats.
    const travel=anchors[1].getBoundingClientRect().top-anchors[0].getBoundingClientRect().top;
    const progress=clamp((header-walk.getBoundingClientRect().top+2)/travel,0,beats.length-.00001);
    const i=Math.floor(progress),within=progress-i,beat=beats[i];
    const p=motion.matches?1:clamp(within*1.45+.015);
    const bounds=plot.getBoundingClientRect(),width=Math.round(bounds.width),height=Math.round(bounds.height);
    const key=[Math.round(progress*140),width,height,motion.matches].join('/');
    if (key===stamp) return;stamp=key;
    if (i!==last) {
      $('#chapter').textContent=beat.chapter;$('#position').textContent=`${i+1} of ${beats.length}`;
      $('#beat-title').textContent=beat.title;$('#beat-title').hidden=!beat.title;
      $('#explain').textContent=beat.text;$('#fig-title').textContent=beat.figure;
      $('#footnote-ref').hidden=!beat.footnote;
      $('#split-note-ref').hidden=!beat.splitNote;
      Array.from($('#beat-links').children).forEach((link,j)=>j===i?link.setAttribute('aria-current','step'):link.removeAttribute('aria-current'));
      last=i;
    }
    plot.setAttribute('viewBox',`0 0 ${width} ${height}`);plot.replaceChildren();
    let caption;
    if (beat.kind==='tree') caption=drawTreeScene(plot,width,height,p,beat.mode,data);
    else if (beat.kind==='forest') caption=drawForestScene(plot,width,height,p,beat.mode,data);
    else caption=drawCheckerboard(plot,width,height,p,beat.mode);
    $('#chart-note').textContent=caption||'';
    const intro=$('.story-text');
    const enter=clamp(within/.08),leave=clamp((1-within)/.10);
    intro.style.opacity=motion.matches?1:Math.min(i===0?1:.5+.5*enter,i===beats.length-1?1:.5+.5*leave);
    intro.style.transform=motion.matches?'none':`translateY(${((1-enter)*7-(1-leave)*7).toFixed(1)}px)`;
    $('.progress').style.width=`${100*clamp((progress+1)/beats.length)}%`;
  }
  const update=()=>{if(!frame)frame=requestAnimationFrame(paint);};
  addEventListener('scroll',update,{passive:true});
  addEventListener('resize',()=>{stamp='';update();});
  motion.addEventListener('change',()=>{stamp='';update();});
  await document.fonts.ready;
  if(location.hash==='#split-score') $('#split-score').open=true;
  const target=document.getElementById(location.hash==='#target'?'weights':location.hash.slice(1));
  if(target) target.scrollIntoView({behavior:'instant'});
  paint();
}
init().catch(error=>{$('#chart-note').textContent='The figure could not load. The complete simulation is available in the R script below.';console.error(error);});
