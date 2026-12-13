// Rebuild both static entry points after changing chapter text or geometry.
// Run from anywhere: node docs/what-models-learn/build.mjs
import {writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {recapChapter} from './recap.mjs';
import {attentionChapter} from './attention.mjs';
import {representationChapter,saeChapter} from './representations.mjs';
import {evidenceChapter} from './evidence.mjs';
import {esc,tex} from './shared.mjs';
const require=createRequire(import.meta.url);
globalThis.katex=require('../attention/vendor/katex/katex.min.js');
const chapters=[recapChapter,attentionChapter,representationChapter,saeChapter,evidenceChapter];
const sourcesHTML=sources=>(sources||[]).map(s=>`<a href="${esc(s.url)}">${esc(s.label)}</a>`).join(' ');
const prose=value=>String(value).split(/(\$[^$]+\$)/g).map(part=>part.startsWith('$')&&part.endsWith('$')?tex(part.slice(1,-1)):esc(part)).join('');
const sceneContext=scene=>scene.ideaNumber?`Big idea ${scene.ideaNumber} of 9`:(scene.paper||'');
const firstIdeas=recapChapter.scenes.filter((scene,index,scenes)=>scene.ideaNumber&&!scenes.slice(0,index).some(previous=>previous.ideaNumber===scene.ideaNumber));
const sceneLink=(scene,reading=false)=>reading?`#reading-${scene.id}`:`./reading.html#reading-${scene.id}`;
const lectureMap=(reading=false)=>`<section class="lecture-map" id="lecture-map" aria-labelledby="map-title${reading?'-reading':''}">
  <h2 id="map-title${reading?'-reading':''}">The lecture</h2>
  <p>The first part follows the nine claims in our Big Ideas chapter, in their original order.</p>
  <div class="map-columns">
    <div><h3 class="map-heading">Nine big ideas</h3><ol class="idea-list">${firstIdeas.map(scene=>`<li><a href="${sceneLink(scene,reading)}"${reading?'':` data-scene-link="${scene.id}"`}>${esc(scene.ideaTitle)}</a></li>`).join('')}</ol></div>
    <div><h3 class="map-heading">Attention as explanation</h3><p>What does an attention map explain? Follow Jain and Wallace’s evidence, Wiegreffe and Pinter’s objections, and the tests proposed in <em>Attention is not not Explanation</em>.</p>
    <ol class="debate-list">${attentionChapter.scenes.map(scene=>`<li><a href="${sceneLink(scene,reading)}"${reading?'':` data-scene-link="${scene.id}"`}>${esc(scene.title)}</a></li>`).join('')}</ol>
    <p class="map-following">Then: <a href="#representations">representations and superposition</a>, <a href="#sparse-autoencoders">sparse autoencoders</a>, and <a href="#evidence">the evidence needed to interpret a feature</a>.</p></div>
  </div>
</section>`;
const head=title=>`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="robots" content="noindex">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="Nine big ideas in machine learning for social research, the Attention is not Explanation / Attention is not not Explanation debate, superposition, and sparse autoencoders. POLS 4728.">
  <meta name="theme-color" content="#ffffff">
  <title>${esc(title)} · POLS 4728</title>
  <link rel="stylesheet" href="../attention/vendor/katex/katex.min.css">
  <link rel="stylesheet" href="./style.css">
</head>`;
const masthead=`<header class="masthead"><a href="../">POLS 4728 · ML &amp; AI for the Social Sciences</a><span>Final lecture · Fall 2026</span></header>`;
const footer=`<footer class="site-footer">POLS 4728 · Machine Learning and Artificial Intelligence for the Social Sciences</footer>`;
const readingLinks=chapters.map(c=>`<a href="#${c.id}">${esc(c.label)}</a>`).join('');
const references=[
  ['Tom Mitchell','Key Ideas in Machine Learning','2017','https://www.cs.cmu.edu/~tom/mlbook/keyIdeas.pdf','The starting point for the course recap.'],
  ['Lundberg & Lee','A Unified Approach to Interpreting Model Predictions','2017','https://arxiv.org/abs/1705.07874','Shapley allocations of a prediction difference.'],
  ['Janzing et al.','Feature relevance quantification in explainable AI: A causal problem','2020','https://proceedings.mlr.press/v108/janzing20a.html','The explanatory question encoded by different replacement distributions.'],
  ['Devlin et al.','BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding','2019','https://aclanthology.org/N19-1423/','Masked-word training and contextual representations used in downstream tasks.'],
  ['Chernozhukov et al.','Double/debiased machine learning for treatment and structural parameters','2018','https://academic.oup.com/ectj/article/21/1/C1/5056401','Orthogonal scores and cross-fitting.'],
  ['Jain & Wallace','Attention is not Explanation','2019','https://aclanthology.org/N19-1357/','Experiments questioning attention as faithful input importance.'],
  ['Wiegreffe & Pinter','Attention is not not Explanation','2019','https://aclanthology.org/D19-1002/','Explanatory claims, model components, and alternative tests.'],
  ['Kobayashi et al.','Attention is Not Only a Weight','2020','https://aclanthology.org/2020.emnlp-main.574/','Why transformed value vectors matter.'],
  ['Elazar et al.','Amnesic Probing','2021','https://aclanthology.org/2021.tacl-1.10/','Information present in a representation and information used by a model.'],
  ['Elhage et al.','Toy Models of Superposition','2022','https://transformer-circuits.pub/2022/toy_model/index.html','Sparse features, overlapping directions, and interference.'],
  ['Bricken et al.','Towards Monosemanticity','2023','https://transformer-circuits.pub/2023/monosemantic-features/','Sparse dictionary learning for a small transformer.'],
  ['Cunningham et al.','Sparse Autoencoders Find Highly Interpretable Features in Language Models','2023; ICLR 2024','https://arxiv.org/abs/2309.08600','Methods, interpretability comparisons, and interventions.'],
  ['Templeton et al.','Scaling Monosemanticity','2024','https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html','Features and steering in Claude 3 Sonnet.'],
  ['Gao et al.','Scaling and Evaluating Sparse Autoencoders','2024; ICLR 2025','https://arxiv.org/abs/2406.04093','Sparsity, reconstruction, and evaluation at scale.'],
  ['Leask et al.','Sparse Autoencoders Do Not Find Canonical Units of Analysis','2025','https://arxiv.org/abs/2502.04878','Incomplete dictionaries and features that can decompose further.']
];
const readingList=`<ol class="references">${references.map(([author,title,year,url,description])=>`<li>${esc(author)} (${esc(year)}). <a href="${url}">${esc(title)}</a>.<span>${esc(description)}</span></li>`).join('\n')}</ol>`;
const stages=chapters.map((chapter,chapterIndex)=>{
  const scene=chapter.scenes[0];
  return `<section class="story" id="${chapter.id}" aria-labelledby="${chapter.id}-heading" style="--scene-count:${chapter.scenes.length}">
    ${chapter.scenes.map((s,i)=>`<span class="scene-anchor" id="scene-${s.id}" data-scene-index="${i}" aria-hidden="true"></span>`).join('')}
    <div class="stage">
      <div class="stage-top"><h2 id="${chapter.id}-heading"><span class="chapter-number">${String(chapterIndex+1).padStart(2,'0')}</span>${esc(chapter.title)}</h2><div class="stage-tools"><a data-field="notes" href="./reading.html#reading-${scene.id}">Read as notes</a><span data-field="counter">1 / ${chapter.scenes.length}</span></div></div>
      <div class="scene-layout">
        <div class="narration" data-field="narration">
          <p class="scene-context" data-field="context"${sceneContext(scene)?'':' hidden'}>${esc(sceneContext(scene))}</p>
          <h3 data-field="title">${esc(scene.title)}</h3>
          <p class="body" data-field="body">${esc(scene.body)}</p>
          <div class="equation" data-field="equation"${scene.formula?'':' hidden'}>${scene.formula?tex(scene.formula,true):''}</div>
          <p class="detail" data-field="detail"${scene.detail?'':' hidden'}>${esc(scene.detail||'')}</p>
        </div>
        <figure class="visual"><svg data-field="diagram" viewBox="0 0 720 480" role="img" aria-label="${esc(scene.visual)}">${scene.draw(1,{mobile:false,reducedMotion:true,width:720,height:480})}</svg></figure>
      </div>
      <div class="scene-footer"><div class="scene-sources" data-field="sources">${sourcesHTML(scene.sources)}</div><span class="scroll-cue">Scroll to continue ↓</span></div>
      <div class="progress" aria-hidden="true"><span data-field="progress"></span></div>
    </div>
  </section>`;
}).join('\n');
const index=`${head('Big ideas and interpretability')}
<body>
<a class="skip-link" href="#big-ideas">Skip to the lesson</a>
${masthead}
<p class="print-notice">This printout contains only the current scene in each chapter. For the complete lecture, open and print <a href="./reading.html">the reading view</a>.</p>
<main>
  <section class="hero" aria-labelledby="page-title">
    <div class="hero-copy">
      <p class="eyebrow">A final lecture</p>
      <h1 id="page-title">Big ideas<span>and interpretability</span></h1>
      <p>Nine lessons from machine learning, then a closer look at attention, superposition, and sparse autoencoders.</p>
      <div class="hero-links"><a href="#big-ideas">Begin the story ↓</a><a href="./reading.html">Read as notes</a></div>
    </div>
    <figure class="hero-art"><img src="../word2vec/assets/vector-cave.png" width="1536" height="1024" alt="Two round explorers enter a cave of large vector arrows; one holds a lantern to see the directions."></figure>
    <div class="hero-footer"><span>Big ideas · attention · representations</span><span>Scroll in either direction.</span></div>
  </section>
  <nav class="chapter-nav" aria-label="Lecture chapters">${readingLinks}</nav>
  <noscript><p class="js-warning">The animated diagrams need JavaScript. The <a href="./reading.html">complete reading view</a> includes every explanation, equation, and final diagram without JavaScript.</p></noscript>
  ${lectureMap()}
  ${stages}
  <section class="closing" id="readings" aria-labelledby="closing-title">
    <p class="eyebrow">The question determines the evidence</p>
    <h2 id="closing-title">What have we learned?</h2>
    <p>A useful prediction, an interpretable direction, and an explanation of a computation are different achievements. Each can help us ask a better research question.</p>
    <p>For a feature that we call “hawkishness,” we can ask whether it tracks endorsement rather than mere mention, whether the model uses it, and whether it measures the construct we intended. These questions need different tests.</p>
    <h3>Readings</h3>
    <p>Read <em>Attention is not Explanation</em> alongside <em>Attention is not not Explanation</em>. For the representation argument, continue with <em>Toy Models of Superposition</em>, <em>Towards Monosemanticity</em>, and <em>Scaling Monosemanticity</em>.</p>
    ${readingList}
    <div class="end-links"><a href="./reading.html">Complete lecture notes</a><a href="../attention/">Attention in more detail</a><a href="../">Course home</a></div>
  </section>
</main>
${footer}
<script src="../attention/vendor/katex/katex.min.js"></script>
<script type="module" src="./story.mjs"></script>
</body>
</html>`;

const reading=`${head('Big ideas and interpretability — reading view')}
<body>
${masthead}
<main class="reading" id="top">
  <p class="eyebrow">Final lecture · Reading view</p>
  <h1>Big ideas and interpretability</h1>
  <p class="lede">Nine big ideas in machine learning for social research, followed by the attention debate and the interpretation of learned representations.</p>
  <p><a href="./index.html">Open the scrollytelling page</a>. These notes develop each scene’s argument alongside its completed diagram. They can be printed or read without JavaScript.</p>
  <nav class="reading-nav" aria-label="Lecture chapters">${readingLinks}<a href="#references">Readings</a></nav>
  ${lectureMap(true)}
  ${chapters.map((chapter,index)=>`<section id="${chapter.id}"><h2>${index+1}. ${esc(chapter.title)}</h2>${chapter.intro?`<p>${esc(chapter.intro)}</p>`:''}${chapter.scenes.map(scene=>`<section class="reading-scene" id="reading-${scene.id}">${sceneContext(scene)?`<p class="scene-context">${esc(sceneContext(scene))}</p>`:''}<h3>${esc(scene.title)}</h3><p>${esc(scene.body)}</p>${scene.formula?`<div class="equation">${tex(scene.formula,true)}</div>`:''}${scene.detail?`<p class="scene-detail">${esc(scene.detail)}</p>`:''}${(scene.notes||[]).map(paragraph=>`<p>${prose(paragraph)}</p>`).join('\n')}<figure><svg class="reading-figure-desktop" viewBox="0 0 720 480" role="img" aria-label="${esc(scene.visual)}">${scene.draw(1,{mobile:false,reducedMotion:true,width:720,height:480})}</svg><svg class="reading-figure-mobile" viewBox="0 0 420 400" role="img" aria-label="${esc(scene.visual)}">${scene.draw(1,{mobile:true,reducedMotion:true,width:420,height:400})}</svg><figcaption class="scene-description">${esc(scene.visual)}</figcaption></figure><p class="scene-sources">${sourcesHTML(scene.sources)}</p></section>`).join('\n')}<a class="back-top" href="#top">Back to contents ↑</a></section>`).join('\n')}
  <section id="references"><h2>Readings</h2>${readingList}</section>
</main>
${footer}
</body>
</html>`;
writeFileSync(new URL('./index.html',import.meta.url),index);
writeFileSync(new URL('./reading.html',import.meta.url),reading);
console.log(`Built ${chapters.length} chapters and ${chapters.reduce((n,c)=>n+c.scenes.length,0)} scenes.`);
