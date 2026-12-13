import {C,clamp,ease,lerp,num,m,text,line,rect,circle,arrow,group} from './shared.mjs';
import {optimizationDrawing,logLossDrawing,transferDrawing,shapDefinitionsDrawing,reluDrawing,compressionDrawing,embeddingsDrawing,orthogonalityDrawing,crossFittingDrawing,aucTableDrawing} from './big-ideas-visuals.mjs';
export {optimizationSample,optimalSlope,optimizationLoss,bernoulliLogLoss,binaryEntropy,correlatedShap,reluBottleneck,minShap,mechanismFunctions} from './big-ideas-visuals.mjs';

const mitchell={label:'Mitchell · Key Ideas in Machine Learning',url:'https://www.cs.cmu.edu/~tom/mlbook/keyIdeas.pdf'};
const tabicl={label:'TabICL documentation',url:'https://tabicl.readthedocs.io/en/latest/'};
const autogluon={label:'AutoGluon documentation',url:'https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html'};
const dml={label:'Chernozhukov et al. · Double/debiased machine learning',url:'https://www.nber.org/papers/w23564'};
const bert={label:'Devlin et al. · BERT',url:'https://arxiv.org/abs/1810.04805'};
const shap={label:'Lundberg & Lee · SHAP',url:'https://arxiv.org/abs/1705.07874'};
const shapDefinitions={label:'Janzing et al. · Feature relevance',url:'https://proceedings.mlr.press/v108/janzing20a.html'};

export const lossSample=Object.freeze([1,1,1,5]);
export const squaredLoss=a=>lossSample.reduce((s,y)=>s+(y-a)**2,0)/lossSample.length;
export const absoluteLoss=a=>lossSample.reduce((s,y)=>s+Math.abs(y-a),0)/lossSample.length;
export const bearRows=Object.freeze([[0,0],[0,1],[1,0],[1,1]].map(([B,A])=>Object.freeze({B,A,BA:B*A,p:1/(1+Math.exp(-(-1+2*Number(B===A))))})));
// Means of the instructor's paired 12-seed experiment; these are fixed results,
// not browser-generated model fits. The README records the design and settings.
export const bearAuc=Object.freeze([
  {name:'Oracle',short:'Oracle',raw:.730,product:.730},
  {name:'Random forest',short:'Forest',raw:.525,product:.644},
  {name:'TabICLv2',short:'TabICLv2',raw:.695,product:.728},
  {name:'AutoGluon',short:'AutoGluon',raw:.693,product:.723}
]);
export const signal=x=>.5+.19*Math.sin(2*Math.PI*x);
const xs=[.06,.18,.3,.43,.57,.7,.82,.94];
const noise=[.11,-.12,.14,-.12,.13,-.14,.1,-.09];
export const noiseSample=Object.freeze(xs.map((x,i)=>Object.freeze({x,y:signal(x)+noise[i]})));
export function interpolatingRule(x){
  if(x<=xs[0])return signal(x)+noise[0];
  if(x>=xs.at(-1))return signal(x)+noise.at(-1);
  const j=xs.findIndex(v=>v>=x),q=(x-xs[j-1])/(xs[j]-xs[j-1]);
  return signal(x)+lerp(noise[j-1],noise[j],q);
}
const curve=(fn,x0,y0,w,h,xmax=1,ymax=1)=>`<path d="${Array.from({length:121},(_,i)=>{const x=i*xmax/120;return `${i?'L':'M'}${x0+x/xmax*w},${y0+h-fn(x)/ymax*h}`;}).join(' ')}" fill="none" stroke="${C.blue}" stroke-width="3"/>`;

function lossDrawing(t,{mobile,width}){
  const q=ease(t),out=[];
  const panels=mobile?[{x:48,y:40,w:334,h:112,title:'Squared loss',fn:squaredLoss,target:2,color:C.blue},{x:48,y:238,w:334,h:112,title:'Absolute loss',fn:absoluteLoss,target:1,color:C.rust}]:[{x:48,y:90,w:275,h:270,title:'Squared loss',fn:squaredLoss,target:2,color:C.blue},{x:405,y:90,w:275,h:270,title:'Absolute loss',fn:absoluteLoss,target:1,color:C.rust}];
  for(const p of panels){
    out.push(text(p.title,p.x+p.w/2,p.y-12,mobile?21:24,p.color));
    out.push(line(p.x,p.y+p.h,p.x+p.w,p.y+p.h,C.rule),line(p.x,p.y,p.x,p.y+p.h,C.rule));
    out.push(curve(p.fn,p.x,p.y,p.w,p.h,5,13).replace(`stroke="${C.blue}"`,`stroke="${p.color}"`));
    for(const x of [0,1,2,3,4,5])out.push(text(x,p.x+x/5*p.w,p.y+p.h+22,mobile?17:19,C.muted));
    const a=lerp(4.5,p.target,q),cx=p.x+a/5*p.w,cy=p.y+p.h-p.fn(a)/13*p.h;
    out.push(line(cx,cy,cx,p.y+p.h,p.color,1.5,'stroke-dasharray="4 5"'),circle(cx,cy,6,p.color));
    out.push(m(`a=${num(a)}`,cx,Math.max(p.y+15,cy-26),116,42,mobile?21:23,p.color));
  }
  if(!mobile)out.push(text('Prediction',width/2,423,22,C.muted),text('loss',20,80,19,C.muted,'start'));
  return out.join('');
}
function fitDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?46:65,y0=mobile?58:68,w=width-x0-30,h=height-y0-74;
  const out=[line(x0,y0+h,x0+w,y0+h,C.rule),line(x0,y0,x0,y0+h,C.rule),text('Outcome',x0,y0-25,21,C.ink,'start'),text('Predictor',x0+w/2,y0+h+43,21,C.muted)];
  for(const v of [0,.5,1])out.push(text(v,x0-14,y0+h-v*h+6,18,C.muted,'end'));
  out.push(curve(signal,x0,y0,w,h).replace(`stroke="${C.blue}"`,`stroke="${C.muted}" stroke-dasharray="7 6"`));
  const f=x=>lerp(signal(x),interpolatingRule(x),q);
  out.push(curve(f,x0,y0,w,h));
  noiseSample.forEach(({x,y})=>{const px=x0+x*w,py=y0+h-y*h;out.push(line(px,py,px,y0+h-f(x)*h,C.rust,2),circle(px,py,5,C.paper,`stroke="${C.ink}" stroke-width="2"`));});
  out.push(line(x0+10,y0+12,x0+43,y0+12,C.muted,2,'stroke-dasharray="7 6"'),text('Generating mean',x0+53,y0+19,mobile?18:20,C.muted,'start'));
  out.push(text(q>.98?'Training residuals: zero':'Fitting the sample',x0+w/2,y0+h+70,mobile?19:22,C.blue));
  return out.join('');
}
function bearDrawing(t,{mobile,width,height}){
  const q=ease(t),left=mobile?38:90,right=width-(mobile?28:65),span=right-left;
  const bX=left+span*.06,aX=left+span*.29,baX=lerp(aX,left+span*.53,q),pX=lerp(left+span*.62,left+span*.83,q);
  const header=mobile?54:66,rowH=mobile?66:72,top=header+48;
  let out=m('B',bX,header,50,45,25)+m('A',aX,header,50,45,25)+group(m('BA',baX,header,70,45,25,C.rust),q)+m('\\Pr(Y=1)',pX,header,mobile?110:145,45,mobile?22:25);
  out+=line(left-7,header+25,right,header+25,C.rule);
  bearRows.forEach((r,i)=>{
    const y=top+i*rowH;
    out+=text(r.B,bX,y,24)+text(r.A,aX,y,24)+group(text(r.BA,baX,y,24,C.rust),q)+text(r.p.toFixed(3),pX,y,24,r.B===r.A?C.blue:C.muted);
  });
  out+=line(left-7,top+3*rowH+20,right,top+3*rowH+20,C.rule);
  out+=text('The same four cases',width/2,height-13,mobile?20:23,C.muted);
  return out;
}
function aucDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?130:240,x1=width-38,w=x1-x0,top=mobile?66:85,gap=mobile?73:79,base=top+3*gap+43;
  const X=v=>x0+(v-.5)/.25*w;
  let out=circle(mobile?31:92,18,5,C.paper,`stroke="${C.muted}" stroke-width="2"`)+text('Without interaction',mobile?44:105,24,mobile?17:19,C.muted,'start');
  out+=circle(mobile?252:425,18,5,C.blue)+text('With interaction',mobile?265:438,24,mobile?17:19,C.blue,'start');
  out+=line(x0,base,x1,base,C.rule);
  for(const v of [.5,.6,.7,.75])out+=line(X(v),base,X(v),base+5,C.rule)+text(v.toFixed(2),X(v),base+26,mobile?17:19,C.muted);
  bearAuc.forEach((r,i)=>{
    const y=top+i*gap,v=lerp(r.raw,r.product,q);
    out+=text(mobile?r.short:r.name,x0-18,y+6,mobile?19:23,C.ink,'end');
    out+=line(X(r.raw),y,X(v),y,C.blue,3)+circle(X(r.raw),y,6,C.paper,`stroke="${C.muted}" stroke-width="2"`)+circle(X(v),y,4.2,C.blue);
    out+=text(`${r.raw.toFixed(3)} → ${v.toFixed(3)}`,x0+w/2,y+27,mobile?19:21,C.muted);
  });
  return out;
}
export const residualToy=Object.freeze({d:[-1,-.5,.5,1],y:[-.7,-.5,.5,.7],md:[1.1,.8,.45,1.3],my:[.8,1.25,.9,1.6]});
export const residualSlope=residualToy.d.reduce((s,d,i)=>s+d*residualToy.y[i],0)/residualToy.d.reduce((s,d)=>s+d*d,0);
function dmlDrawing(t,{mobile,width,height}){
  const q=ease(t),x0=mobile?54:75,y0=mobile?55:70,w=width-x0-35,h=height-y0-70;
  const X=v=>x0+(v+1.5)/4.5*w,Y=v=>y0+h-(v+1.5)/4.5*h;
  let out=line(x0,Y(0),x0+w,Y(0),C.rule)+line(X(0),y0,X(0),y0+h,C.rule);
  out+=text('Outcome',x0,y0-20,mobile?19:22,C.muted,'start')+text('Treatment',x0+w/2,height-9,mobile?19:22,C.muted);
  residualToy.d.forEach((d,i)=>{
    const y=residualToy.y[i],rawD=d+residualToy.md[i],rawY=y+residualToy.my[i];
    const dx=lerp(rawD,d,q),dy=lerp(rawY,y,q);
    out+=circle(X(rawD),Y(rawY),5,C.paper,`stroke="${C.light}" stroke-width="2"`);
    out+=line(X(rawD),Y(rawY),X(dx),Y(dy),C.light,2,'stroke-dasharray="4 4"');
    out+=circle(X(dx),Y(dy),6,C.blue);
  });
  out+=group(line(X(-1.25),Y(-1.25*residualSlope),X(1.25),Y(1.25*residualSlope),C.rust,3),q);
  out+=text(q>.99?'Residuals enter the final regression':'Subtract cross-fitted predictions',width/2,height-40,mobile?18:21,C.blue);
  return out;
}

export const BIG_IDEAS=Object.freeze([
  'Machine learning is optimization',
  'Optimization requires value judgments',
  'Optimization has negative side effects',
  'Optimization has positive side effects',
  'Interpretability is in the eye of the beholder',
  'Good deep learning algorithms find good embeddings',
  'Fancy algorithms still need hints',
  'Causal ML is war against overfitting and regularization bias',
  "Double ML isn't very ML after you're done residualizing"
]);
const idea=(number,scene)=>({ideaNumber:number,ideaTitle:BIG_IDEAS[number-1],...scene});

export const recapChapter={
  id:'big-ideas',label:'Big ideas',title:'Nine big ideas in machine learning',
  intro:'The nine ideas organize the review: what optimization asks for, what it produces, how we interpret its results, and how prediction enters a social-science research design.',
  scenes:[
    idea(1,{
      id:'optimization',title:'1. Machine learning is optimization',
      body:'Supervised learning begins with a loss function. Training searches a class of prediction rules for one with low loss on the observed data, often with a penalty or constraint. Here a single coefficient moves to reduce the sum of squared prediction errors.',
      formula:String.raw`\widehat R(f)=\frac1n\sum_{i=1}^nL\!\left(y_i,f(x_i)\right)`,
      detail:'A constructed regression through the origin. The observations stay fixed while its slope and residuals change. A small training objective is the optimization result; useful predictions are a further question.',
      visual:'A fitted line rotates toward its least-squares slope. Vertical residuals change and the exact average squared loss decreases.',sources:[mitchell],draw:optimizationDrawing,
      notes:[
        String.raw`The training data are $(x_i,y_i)_{i=1}^n$, the prediction rule is $f$, and $L$ assigns a cost to a prediction error. Empirical risk $\widehat R(f)$ averages that cost over the sample. We choose a function class $\mathcal F$ and search within it; many methods also minimize a complexity penalty $\lambda\Omega(f)$. Architecture, regularization, and the optimization procedure therefore affect which solution we obtain.`,
        'The one-coefficient illustration has an exactly computable least-squares solution. Large neural-network objectives can be nonconvex, so their training procedures need not find a global minimizer. The common idea is still optimization of a specified criterion, rather than an algorithm independently deciding what success should mean.'
      ]
    }),
    idea(2,{
      id:'objective',title:'2. Optimization requires value judgments',
      body:'Which mistakes should count, and how much? Squared loss and absolute loss give different answers even for the same observations. Choosing an objective is part of defining the research problem; it cannot be delegated to the optimizer without already supplying a criterion.',
      formula:String.raw`a_{\rm squared}=2,\qquad a_{\rm absolute}=1`,
      detail:'Constructed sample: 1, 1, 1, 5. Both curves show average loss on these observations, using the same vertical scale.',
      visual:'Two loss curves move candidate predictions toward the sample mean of two and median of one under squared and absolute loss respectively.',sources:[mitchell],draw:lossDrawing,
      notes:[
        'Squared error emphasizes large deviations and is minimized in the population by a conditional mean. Absolute error is minimized by a conditional median. In the sample shown here, the mean is two and the median is one; the disagreement is entirely due to the objective.',
        'A target, a unit of prediction, an evaluation population, and a loss function together specify what the learner is being asked to accomplish. The appropriate tradeoff depends on the substantive use of the prediction. Changing the loss or weighting some errors more heavily changes the question.'
      ]
    }),
    idea(2,{
      id:'log-loss',title:'Log loss asks for probabilities',
      body:'For seven positive and three negative outcomes, log loss is minimized by predicting probability 0.7. It rewards a probability distribution, rather than only a class label. Confidently assigning little probability to an observed outcome is especially costly.',
      formula:String.raw`\bar L(p)=-0.7\log p-0.3\log(1-p)`,
      detail:'The curve is the exact average log loss for seven ones and three zeros. Its minimum is the entropy of that empirical Bernoulli distribution, measured in nats.',
      visual:'A point moves along a convex log-loss curve toward the empirical success frequency of 0.7. The observed outcomes do not change.',sources:[mitchell],draw:logLossDrawing,
      notes:[
        String.raw`For an outcome $y$, logarithmic loss is $-\log p(y)$. The expected loss under a true distribution $q$ is cross-entropy: $H(q,p)=H(q)+D_{\rm KL}(q\Vert p)$. Its minimum occurs at $p=q$, when the remaining expected loss is the entropy $H(q)$. Thus irreducible uncertainty can leave positive optimal loss.`,
        'A probability estimate, a conditional mean, a conditional median, and a classification decision are distinct outputs. The correct objective depends on which of those outputs the research task requires. Good performance under one loss does not automatically imply good performance under another.'
      ]
    }),
    idea(3,{
      id:'fitting-noise',title:'3. Optimization has negative side effects',
      body:'A flexible rule can improve its training objective by fitting accidental features of the sample. Here the fitted curve passes through every observed outcome, including the noise. Regularization and validation help select patterns that generalize to new observations.',
      formula:String.raw`\widehat f(x_i)=y_i\;\nRightarrow\;\widehat f(x)=\mathbb E[Y\mid X=x]`,
      detail:'Eight constructed outcomes around a known generating mean. The blue curve interpolates the sample; the dashed curve is the generating mean.',
      visual:'The fitted curve bends toward each of eight outcomes while the generating mean stays fixed. Every training residual shrinks to zero.',sources:[mitchell],draw:fitDrawing,
      notes:[
        'The training objective contains the realized sample, including its noise. Optimizing that objective more successfully can therefore worsen prediction on another sample. Training fit and generalization are different quantities; a sufficiently flexible learner can achieve perfect training fit without learning the population relationship.',
        'Regularization restricts or penalizes the fit. Validation evaluates the procedure on observations excluded from fitting, and test data should be reserved for the final evaluation rather than reused to choose the procedure. Regularization can introduce bias, which becomes especially consequential when a prediction is later inserted into another estimator.'
      ]
    }),
    idea(4,{
      id:'positive-side-effects',title:'4. Optimization has positive side effects',
      body:'Predicting a masked word or the next token can require useful internal distinctions. Training for that immediate objective can therefore produce features that help with other tasks. A later classifier or retrieval system can reuse the learned representation.',
      formula:String.raw`\text{text}\longmapsto h_\theta(\text{text})\longmapsto\text{prediction}`,
      detail:'The moving word positions are an illustrative sketch, not measured embeddings. Transfer is a possible benefit of prediction training, not a guarantee for every new task.',
      visual:'A word-prediction task feeds an internal representation. Illustrative feature points reorganize into groups that a new classifier could use.',sources:[bert],draw:transferDrawing,
      notes:[
        'Masked-language modeling predicts a hidden token from its context; next-token prediction predicts the following token from the available prefix. These immediate objectives can encourage representations of syntax, meaning, and relationships useful beyond the pretraining task. The reusable features are a positive side effect of optimizing prediction.',
        'One can use a pretrained representation as input to a new estimator or adapt the pretrained model through fine-tuning. This does not establish that every direction is meaningful, that every downstream task will benefit, or that an embedding is already a valid measure of a social-science construct. Those are subsequent empirical questions.'
      ]
    }),
    idea(5,{
      id:'interpretability-definitions',title:'5. Interpretability is in the eye of the beholder',
      body:'An explanation answers a question. Interventional SHAP asks about the prediction function under a particular replacement rule; conditional SHAP also uses the information carried by correlated inputs. Both are precise calculations, yet they can allocate the same prediction difference differently.',
      formula:String.raw`\begin{aligned}\phi^{\rm int}&=(0.5,0)\\\phi^{\rm cond}&=(0.5-0.25\rho,\,0.25\rho)\end{aligned}`,
      detail:'Final state: X₁ = X₂ are balanced binary variables; f(x) = x₁ and x = (1,1). The animation increases their correlation from zero to one. Both allocations sum to 1 − 0.5.',
      visual:'Interventional attribution remains entirely on the input the function uses. As a second input becomes more correlated with it, conditional SHAP transfers some credit to the informative copy.',sources:[shap,shapDefinitions],draw:shapDefinitionsDrawing,
      notes:[
        String.raw`For a coalition $S$, an interventional replacement game can use $v_{\rm int}(S)=\mathbb E[f(x_S,X_{-S})]$, whereas a conditional game uses $v_{\rm cond}(S)=\mathbb E[f(X)\mid X_S=x_S]$. The Shapley allocation rule can be identical while these underlying coalition values differ. Choosing the game is part of specifying the explanatory question.`,
        String.raw`In the final construction, $X_1=X_2\sim\mathrm{Bernoulli}(1/2)$ and $f(x_1,x_2)=x_1$. At $(1,1)$ the explained difference is $1-1/2=1/2$. Interventional SHAP gives the unused second input zero credit. Conditional SHAP splits the credit because either observed input reveals the first. During the animation, balanced margins and correlation $\rho$ imply $\Pr(X_1=1\mid X_2=1)=(1+\rho)/2$, so the conditional allocation is $(1/2-\rho/4,\rho/4)$.`,
        'What a reader finds useful or satisfying depends partly on purpose. Whether a summary faithfully preserves the claimed relationship can still be tested objectively. Neither this choice of SHAP game nor the label “interventional” by itself identifies a causal effect in society.'
      ]
    }),
    idea(5,{
      id:'relu-bottleneck',title:'A neural network can have an exact short explanation',
      body:'A campaign can make only as many distinct outreach attempts as its volunteer capacity and usable voter records permit. Two ReLU units encode this bottleneck exactly: available capacity minus the capacity left unused when records run out.',
      formula:String.raw`h_1=[x_1]_+,\quad h_2=[x_1-x_2]_+,\quad f=h_1-h_2`,
      detail:'Inputs lie in [0,1], in thousands of attempts or records. Capacity stays at 800 while records increase from 300 to 1,000. One attempt consumes one capacity unit and one previously unused record.',
      visual:'The capacity activation stays fixed. The unused-capacity activation shrinks as records increase, and their difference grows until volunteer capacity becomes the binding constraint.',draw:reluDrawing,
      notes:[
        String.raw`Write $[z]_+=\max\{0,z\}$. Because $x_1\geq0$, the first unit passes through available capacity: $h_1=x_1$. The second measures unused capacity: $h_2=[x_1-x_2]_+$. Consequently $f=x_1-[x_1-x_2]_+=\min\{x_1,x_2\}$. At $(0.8,0.3)$ the hidden activations are $0.8$ and $0.5$, leaving $0.3$ thousand outreach attempts.`,
        'The kink occurs where the binding resource changes. Increasing the nonbinding resource has no local effect; increasing the limiting resource helps one-for-one until the other constraint binds. The computation is transparent, and the bottleneck rule compresses it into a familiar explanation.',
        'This resembles dimensionality reduction in purpose, even though the number of input variables has not fallen. We replace a list of computations with a manageable representation that preserves the relationships of interest. This constructed network admits an exact summary; it does not establish that every large network has one.'
      ]
    }),
    idea(5,{
      id:'interpretation-compresses',title:'Compression can discard the mechanism',
      body:'Minimum, geometric mean, arithmetic mean, and maximum describe different ways inputs combine. Under the same independent uniform input distribution, all four give each input half of total mean-absolute-SHAP importance. That common summary does not recover their different mechanisms.',
      formula:String.raw`\begin{aligned}&\min\{x_1,x_2\},\quad\sqrt{x_1x_2}\\[4pt]&\frac{x_1+x_2}{2},\quad\max\{x_1,x_2\}\end{aligned}`,
      detail:'X₁ and X₂ are independent Uniform(0,1), so conditional and interventional SHAP coincide here. The curves hold x₂ = 0.3; the 50/50 shares summarize the full input population.',
      visual:'A common input moves across four different response curves. Their global relative SHAP importance bars remain identical at fifty percent per input.',sources:[shap],draw:compressionDrawing,
      notes:[
        'Symmetry gives the two inputs equal global mean absolute SHAP within each function. This means equal relative shares, not equal absolute importance across all four functions. Minimum and maximum happen also to have the same mean absolute SHAP, about 0.129 per input in the source calculation, despite opposite kinds of limiting behavior.',
        String.raw`Beeswarm plots can retain variation discarded by the average: the attribution of one input generally depends on the other input. In the additive arithmetic mean, $\phi_j=(x_j-1/2)/2$. Using the unscaled sum $x_1+x_2$ doubles both the attributions and the mean absolute importances.`,
        String.raw`SHAP is not a local derivative. For the minimum at $(0.8,0.3)$, increasing $x_1$ has no local effect, but $\phi_1=0.095833\ldots$. This attribution averages contributions across coalitions relative to the reference distribution. A summary should therefore be judged against the relationship it claims to preserve, rather than against an unspecified ideal of interpretability.`
      ]
    }),
    idea(6,{
      id:'good-embeddings',title:'6. Good deep learning algorithms find good embeddings',
      body:'A useful representation makes relevant similarities and distinctions easier for later computations to use. “Party” can refer to a political organization or a celebration. Attention uses context to build different token representations even when the token itself is the same.',
      formula:String.raw`h_j=h_\theta(x_1,\ldots,x_n;j)`,
      detail:'The two-dimensional paths are chosen for illustration, not extracted from a trained model. Good means useful for a specified task; it does not mean every coordinate names a human concept.',
      visual:'Two occurrences of the same token begin at a shared point. Their contextual representations separate toward political and social meanings as information from their respective sentences is incorporated.',sources:[bert],draw:embeddingsDrawing,
      notes:[
        'Representation learning changes the coordinates presented to later parts of a model. Relationships that are difficult to express directly in the original inputs may become easier to detect in the learned space. The benefit depends on which information the representation preserves and on the task performed with it.',
        'A fixed word embedding assigns the same vector to a token type. A transformer can instead produce a contextual representation for each occurrence by mixing information across the sequence. The attention section develops this operation and asks whether the resulting attention weights can explain a prediction.',
        'Good predictive representations need not assign a separate coordinate to every meaningful feature. The later superposition and sparse-autoencoder sections ask how more features can share a smaller activation space, and what evidence supports a proposed interpretation.'
      ]
    }),
    idea(7,{
      id:'interaction',title:'7. Fancy algorithms still need hints',
      body:'In the simulated bear example, survival is more likely when bear type and response match. Appending their product makes the interaction explicit. It adds a coordinate without adding information, but can change which pattern a learner finds with a small training sample.',
      formula:String.raw`\mathbf1[B=A]=1-B-A+2BA`,
      detail:'B = 1 for brown, 0 for black. A = 1 for lying down, 0 for fighting. This is a synthetic classification problem.',
      visual:'The same four bear-type and response combinations remain fixed while a product column is constructed beside them. Their conditional probabilities do not change.',draw:bearDrawing,
      notes:[
        String.raw`The constructed outcome probability is $\Pr(Y=1\mid B,A)=\operatorname{logistic}(-1+2\mathbf1[B=A])$. It is approximately 0.731 when type and response match, and 0.269 otherwise. Since $BA$ is a deterministic function of the existing inputs, it supplies no new information. It changes the representation and makes the relevant interaction explicit.`,
        'Feature engineering is therefore not limited to recovering information missing from the dataset. It can make an existing relationship easier to express or learn given an algorithm’s inductive bias and a finite sample. Pretraining, fine-tuning, and task-specific adaptation provide other ways to supply useful structure; none eliminates the need to define the task and evaluate it appropriately.'
      ]
    }),
    idea(7,{
      id:'auc',title:'Automation still leaves choices to the researcher',
      body:'The interaction helps the forest, the tabular foundation model, and AutoGluon in these paired simulations. TabICLv2 uses a pretrained prediction procedure; AutoGluon automates fitting, model selection, and ensembling. Neither automates the choice of research target or useful representation.',
      detail:'Mean test AUC across twelve paired datasets: 256 training rows, 2,000 test rows, ten noise features. AutoGluon uses a medium preset, 30-second CPU budget, and no TFM candidates in this comparison.',
      visual:'A table shows oracle AUC 0.730 to 0.730, forest 0.525 to 0.644, TabICLv2 0.695 to 0.728, and AutoGluon 0.693 to 0.723. Blue lines grow to display the gains on a common scale.',sources:[tabicl,autogluon],draw:(t,ctx)=>aucTableDrawing(t,ctx,bearAuc),
      notes:[
        'Both columns retain bear type, response, and ten independent standard-normal noise predictors; the second appends their product. The oracle already knows the true probabilities. Its population AUC is below one because outcomes are stochastic, and the reported 0.730 is a mean empirical test AUC rather than an upper bound on every realized test result.',
        'The forest has 500 bootstrapped trees. TabICLv2 uses four preprocessing ensemble members with fixed pretrained weights. AutoGluon 1.6.1 uses its medium-quality preset and a 30-second CPU budget per fit, with validation drawn from the 256 training observations. This candidate portfolio excludes TFMs; AutoGluon can include them in other configurations.',
        'Tabular foundation models provide one route to automating learning across datasets: pretraining learns a prediction procedure that can use labeled examples as context. AutoML systems automate choices within a modeling pipeline. These are overlapping forms of automation, rather than a guarantee that the user can omit problem formulation, feature construction, adaptation, or honest validation.'
      ]
    }),
    idea(8,{
      id:'orthogonality',title:'8. Causal ML is war against overfitting and regularization bias',
      body:'A nuisance prediction enters another estimator. Its errors can therefore distort the research target, even when prediction is reasonably accurate. An orthogonal score makes the population moment locally insensitive to first-order nuisance errors. Remaining errors still require sufficient control.',
      formula:String.raw`\left.\frac{d}{d\varepsilon}\mathbb E[\psi(W;\theta_0,\eta_0+\varepsilon a)]\right|_{\varepsilon=0}=0`,
      detail:'The curves illustrate local score perturbations ε and ε², not measured estimator biases. Orthogonality addresses sensitivity to nuisance error; identification remains a separate requirement.',
      visual:'As a nuisance perturbation shrinks, a first-order score error decreases linearly while the illustrative orthogonal score error decreases quadratically.',sources:[dml],draw:orthogonalityDrawing,
      notes:[
        String.raw`In partially linear DML, let $m(X)=\mathbb E[D\mid X]$ and $\ell(X)=\mathbb E[Y\mid X]$. The partialling-out score is $\psi(W;\theta,\eta)=(D-m(X))\{Y-\ell(X)-\theta[D-m(X)]\}$, with nuisance functions $\eta=(m,\ell)$. At the truth, its expectation is zero under the identifying assumptions.`,
        String.raw`Orthogonality concerns a derivative of that population moment with respect to nuisance functions, not whether a particular prediction algorithm is unbiased. Under the partially linear model, perturbations $\delta_m$ and $\delta_\ell$ leave terms of the form $\mathbb E[\delta_m\delta_\ell]-\theta_0\mathbb E[\delta_m^2]$ rather than a general first-order term. Convergence rates and other regularity conditions still matter.`,
        'Regularization can improve prediction while biasing a nuisance fit. Orthogonalization makes the final target less sensitive to small versions of those errors. It does not identify the causal parameter by itself, remove all finite-sample error, or justify an arbitrary nuisance estimator regardless of its accuracy.'
      ]
    }),
    idea(8,{
      id:'cross-fitting',title:'Cross-fitting handles a different problem',
      body:'A flexible nuisance model can learn an observation’s own noise. Cross-fitting excludes that observation’s fold from nuisance training, then uses the resulting predictions to evaluate its score. Rotate the held-out fold so that every observation contributes to the final estimate.',
      formula:String.raw`\widehat m^{(-k(i))}(X_i),\qquad\widehat\ell^{(-k(i))}(X_i)`,
      detail:'The superscript −k(i) means that fold k(i), containing observation i, was excluded from the fit. Score evaluation still uses that observation’s measured treatment and outcome.',
      visual:'Three rows rotate which fold is held out. Nuisance models trained on the other two folds send predictions only to the excluded fold for score evaluation.',sources:[dml],draw:crossFittingDrawing,
      notes:[
        'Orthogonality and cross-fitting solve different problems. Orthogonality reduces sensitivity of the moment to nuisance-function error. Cross-fitting limits the own-observation dependence produced when the same outcome is used to fit a flexible nuisance model and evaluate a score with that fitted model.',
        'Within each split, train and tune nuisance functions without using the held-out observations, then predict their outcomes and treatments. Combine scores or residuals across folds. The observations are reused efficiently across the overall procedure, but no observation trains the particular nuisance functions used in its own score.',
        'Cross-fitting does not itself remove regularization bias, and orthogonality does not make deliberate leakage harmless. Neither replaces a defensible identification strategy or an evaluation population appropriate to the research question.'
      ]
    }),
    idea(9,{
      id:'dml',title:"9. Double ML isn't very ML after you're done residualizing",
      body:'In partially linear DML, ML predicts the outcome and treatment from covariates. We subtract those cross-fitted predictions, then estimate one coefficient by regressing the outcome residuals on the treatment residuals. Most of the machine learning has already happened.',
      formula:String.raw`\widehat\theta=\frac{\sum_i\widetilde D_i\widetilde Y_i}{\sum_i\widetilde D_i^2}`,
      detail:'The geometry is constructed. Both nuisance fits exclude the observation’s fold. The final regression is through the origin; a causal interpretation requires the partially linear model’s identifying assumptions.',
      visual:'Observed treatment-outcome points move by subtracting their nuisance predictions. A single line through the origin is then fitted to the residual points.',sources:[dml],draw:dmlDrawing,
      notes:[
        String.raw`Define $\widetilde Y_i=Y_i-\widehat\ell^{(-k(i))}(X_i)$ and $\widetilde D_i=D_i-\widehat m^{(-k(i))}(X_i)$. Ordinary least squares through the origin gives the displayed ratio. Solving that regression’s normal equation is the same as setting the sample partialling-out score to zero.`,
        String.raw`The partially linear model is $Y=\theta_0D+g_0(X)+U$, with appropriate conditional mean restrictions and nonzero residual variation in treatment. Residualizing removes predictable variation associated with $X$; it does not manufacture exogeneity. The target here is a scalar partially linear coefficient, not a fully flexible function of treatment effects.`,
        'The headline describes this familiar partially linear DML construction. Other DML settings, including instrumental variables and treatment-specific outcome models, use other scores. The recurring division of labor is flexible nuisance prediction followed by a deliberately chosen estimating equation for the research target.'
      ]
    })
  ]
};
