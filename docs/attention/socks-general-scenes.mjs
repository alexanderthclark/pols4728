// The general two-token construction precedes any chosen query/key maps.
// Matching follows identity; values carry the fixed first/second slot positions.
export function createGeneralSocksScenes({m,text,line,rect,C}) {
  const matrix='\\begin{bmatrix}a&1-a\\\\b&1-b\\end{bmatrix}';
  const reverseMatrix='\\begin{bmatrix}1-b&b\\\\1-a&a\\end{bmatrix}';
  const values='\\begin{bmatrix}1\\\\-1\\end{bmatrix}';
  const stage=caption=>({caption,equation:'',detail:'',visual:''});
  const color=token=>token==='socks'?C.blue:C.rust;
  const phase=(t,count)=>Math.min(count-1,Math.max(0,Math.floor(t*count)));
  const arrow=(x1,y1,x2,y2)=>line(x1,y1,x2,y2,C.muted,1.5,'marker-end="url(#arrow)"');

  function cells(data,{x,y,cw=112,ch=82,active=-1,rowTokens=null}={}) {
    let out='';
    for(let i=0;i<data.length;i++) {
      const rowColor=rowTokens?color(rowTokens[i]):C.teal;
      if(rowTokens)out+=text(rowTokens[i],x-24,y+i*ch+ch/2+8,25,rowColor,'end');
      for(let j=0;j<data[i].length;j++) {
        if(i===active)out+=rect(x+j*cw+2,y+i*ch+2,cw-4,ch-4,'#f5f5f2','none',3);
        out+=m(data[i][j],x+j*cw+cw/2,y+i*ch+ch/2,cw-4,ch-8,32,C.ink);
      }
      if(i===active)out+=line(x+5,y+(i+1)*ch-3,x+data[i].length*cw-5,y+(i+1)*ch-3,rowColor,2);
    }
    const w=data[0].length*cw,h=data.length*ch;
    return out+`<path d="M${x-4} ${y}h-8v${h}h8 M${x+w+4} ${y}h8v${h}h-8" fill="none" stroke="${C.ink}" stroke-width="1.5"/>`;
  }

  function labeledAttention(data,{rows=['socks','shoes'],columns=['socks','shoes'],active=-1,name='A(X)'}={}) {
    let out=m(name,314,37,390,56,34,C.blue);
    out+=text('source columns',314,88,23,C.muted);
    out+=text('destination',91,107,20,C.muted)+text('rows',91,134,20,C.muted);
    columns.forEach((token,j)=>out+=text(token,255+j*118,128,25,color(token)));
    out+=cells(data,{x:196,y:154,cw:118,ch:82,rowTokens:rows,active});
    out+=m('V',562,86,110,54,34,C.teal)+text('slot values',562,128,21,C.muted);
    out+=cells([['+1'],['-1']],{x:526,y:154,cw:72,ch:82});
    return out;
  }

  function weights(t) {
    const step=phase(t,3);
    let out=labeledAttention([['a','1-a'],['b','1-b']],{active:step<2?step:-1});
    if(step===0) {
      out+=m('a+(1-a)=1',320,390,570,64,37,C.blue);
      out+=text('The socks destination distributes one unit of attention.',320,460,23,C.muted);
    } else if(step===1) {
      out+=m('b+(1-b)=1',320,390,570,64,37,C.rust);
      out+=text('The shoes destination also distributes one unit.',320,460,23,C.muted);
    } else {
      out+=m('0\\leq a,b\\leq1',320,386,570,64,37,C.ink);
      out+=text('Each row sums to one.',320,451,26,C.ink);
      out+=text('The column totals need not be equal.',320,496,24,C.muted);
    }
    return out;
  }

  function pooling(t) {
    const step=phase(t,4);
    if(step<2) {
      let out=text('Multiply each attention row by the position values.',320,43,25,C.muted);
      out+=m('A(X)',226,104,250,58,34,C.blue)+m('V',458,104,110,58,34,C.teal);
      out+=cells([['a','1-a'],['b','1-b']],{x:114,y:150,cw:112,ch:82,active:step});
      out+=m('\\times',386,232,65,70,36,C.ink);
      out+=cells([['+1'],['-1']],{x:422,y:150,cw:72,ch:82});
      out+=text(step===0?'First destination: socks':'Second destination: shoes',320,372,24,step===0?C.blue:C.rust);
      out+=m(step===0?'u_1=a(1)+(1-a)(-1)=2a-1':'u_2=b(1)+(1-b)(-1)=2b-1',320,445,620,78,32,step===0?C.blue:C.rust);
      return out;
    }
    let out=m('U=A(X)V',215,75,350,66,34,C.blue);
    out+=cells([['2a-1'],['2b-1']],{x:155,y:144,cw:130,ch:86});
    out+=text('socks',128,195,23,C.blue,'end');
    out+=text('shoes',128,281,23,C.rust,'end');
    out+=arrow(301,187,380,230)+arrow(301,273,380,230);
    out+=text('mean pooling',478,169,26,C.teal);
    out+=m(step===2?'\\bar u=\\tfrac12(u_1+u_2)':'\\bar u=a+b-1',478,244,300,96,31,C.teal);
    if(step===2) {
      out+=m('\\bar u=\\tfrac12\\bigl[(2a-1)+(2b-1)\\bigr]',320,423,620,88,32,C.ink);
      out+=text('Both destination outputs contribute equally.',320,504,24,C.muted);
    } else {
      out+=m('\\bar u=\\tfrac12(2a+2b-2)=a+b-1',320,420,620,88,33,C.ink);
      out+=text('The mean depends on total attention to socks.',320,504,24,C.muted);
    }
    return out;
  }

  function reversal(t) {
    const step=phase(t,4);
    let out='';
    if(step===0) {
      // This is the intermediate column permutation, not yet A(X_rev).
      out=labeledAttention([['1-a','a'],['1-b','b']],{columns:['shoes','socks'],name:''});
      out+=text('1. Exchange the source columns.',320,38,27,C.ink);
      out+=text('Matching follows token identity.',320,385,27,C.ink);
      out+=text('The destination rows still need to move.',320,451,25,C.muted);
      out+=text('The first and second slot values remain +1 and −1.',320,505,23,C.muted);
      return out;
    }
    out=labeledAttention([['1-b','b'],['1-a','a']],{rows:['shoes','socks'],columns:['shoes','socks'],name:'A(X_{\\mathrm{rev}})'});
    if(step===1) {
      out+=text('2. Exchange the destination rows.',320,377,27,C.ink);
      out+=m('U_{\\mathrm{rev}}=\\begin{bmatrix}1-2b\\\\1-2a\\end{bmatrix}',320,464,550,140,33,C.rust);
    } else if(step===2) {
      out+=m('\\bar u_{\\mathrm{rev}}=\\tfrac12\\bigl[(1-2b)+(1-2a)\\bigr]',320,386,620,80,30,C.rust);
      out+=m('\\bar u_{\\mathrm{rev}}=-(a+b-1)',320,479,620,72,36,C.rust);
    } else {
      out+=m('\\bar u=a+b-1',163,374,310,62,29,C.blue);
      out+=m('\\bar u_{\\mathrm{rev}}=-(a+b-1)',469,374,330,62,28,C.rust);
      out+=text('The means differ exactly when',320,441,26,C.ink);
      out+=m('a+b\\ne1',320,495,560,68,42,C.teal);
    }
    return out;
  }

  return [
    {id:'socks-general-weights',viewBox:'0 0 640 540',part:'02 · Which attention patterns work?',label:'Keep the attention weights general',title:'Leave the attention weights open.',
      caption:'Our chosen value map reads only slot position: one scalar per token. That makes V a 2 × 1 matrix, unchanged when the tokens reverse. Leave the attention weights a and b symbolic.',
      equation:'A(X)='+matrix+',\\qquad V='+values+',\\qquad 0\\leq a,b\\leq1',
      detail:'Rows name the destination token and columns name the source token. Thus a is how much the socks destination reads from socks, while b is how much the shoes destination reads from socks. The remaining weight in each row goes to shoes. We impose an identity-based matching rule: the preference attached to each destination–source pair follows those token identities when their order changes. This is a particular construction for the function A(X), not a property of every input-dependent attention matrix. No numerical attention weights or query/key maps have been chosen. Finite unmasked softmax gives strictly interior weights; zero and one can be treated as limiting cases. The position values stay attached to slots: the first value is +1 and the second is −1 in either order.',
      visual:'Scroll highlights each destination row and its sum, then shows the nonnegativity condition. Source columns and destination rows are labeled by token identity; the fixed position-value column sits alongside the matrix.',
      reading:'<p>We have fixed <span data-math="W_V=[0,0,1]^\\top"></span>, so <span data-math="V=XW_V=[1,-1]^\\top"></span> in either order. This map discards the token-identity coordinates. Values generally depend on the input; their invariance here follows from this choice. The embedding table, value map, and output map are separate matrices.</p>',
      stage:stage('Our chosen value map reads only slot position: one scalar per token. That makes V a 2 × 1 matrix, unchanged when the tokens reverse.'),draw:weights,discretePhases:true},
    {id:'socks-general-pooling',viewBox:'0 0 640 540',part:'02 · Which attention patterns work?',label:'Compute before choosing numbers',title:'Mix positions, then average outputs.',
      caption:'Multiply the attention matrix by the position values. The socks destination receives 2a−1, and the shoes destination receives 2b−1. Their mean is a+b−1.',
      equation:'U=A(X)V=\\begin{bmatrix}2a-1\\\\2b-1\\end{bmatrix},\\qquad\\bar u=a+b-1',
      detail:'The first row gives a(1)+(1−a)(−1)=2a−1; the second gives b(1)+(1−b)(−1)=2b−1. Mean pooling therefore produces one half of their sum, a+b−1. The source column totals are a+b for socks and 2−a−b for shoes. Equivalently, the mean is one half of the difference between these totals because the two source values are +1 and −1. Each destination row sums to one, but that condition does not force the two source column totals to match.',
      visual:'Scroll first multiplies each attention row by the value column. The complete output vector then replaces the matrix product; both output rows feed mean pooling, and the expression simplifies to a+b−1.',
      stage:stage('Compute both weighted position values, then average the destination outputs.'),draw:pooling,discretePhases:true},
    {id:'socks-general-reversal',viewBox:'0 0 640 540',part:'02 · Which attention patterns work?',label:'Use the same identity-based matching rule',title:'Reverse the tokens and both matrix axes.',
      caption:'Reversing the input exchanges the source columns and destination rows because matching follows token identity. Values remain tied to the first and second slots. The pooled result changes sign.',
      equation:'A(X_{\\mathrm{rev}})='+reverseMatrix+',\\qquad\\bar u_{\\mathrm{rev}}=-(a+b-1)',
      detail:'First reorder the source columns from socks, shoes to shoes, socks. This temporarily gives rows [1−a,a] and [1−b,b], with the destination labels still in their original order. Then reorder the destination rows as well, giving the displayed A(X_rev). The column-only state is an intermediate reindexing, not the completed attention matrix for the reversed input. Multiplication by the unchanged value column [1,−1] gives outputs 1−2b and 1−2a, whose mean is 1−a−b. Hence the two orders have different pooled representations if and only if a+b differs from one. This result depends on our imposed identity-based matching rule. Later, query and key maps that ignore the position coordinate will realize that rule; arbitrary maps that also use position need not make reversal exchange both axes in this way.',
      visual:'Scroll exchanges the source columns, then the destination rows, while the slot-value column stays fixed. The reversed outputs are averaged, and the final state compares the two symbolic means and gives the exact separation condition.',
      stage:stage('Under our identity-based matching rule, reversal swaps both axes of A(X); the position values stay fixed.'),draw:reversal,discretePhases:true}
  ];
}
