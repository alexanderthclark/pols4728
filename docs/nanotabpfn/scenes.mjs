export const scenes=[
 {id:'start',title:'Inside<br>nanoTabPFN.',caption:'Sixteen encounters. One frozen network.',view:'hero',note:'Locally pretrained nanoTabPFN'},
 {id:'table',title:'Sixteen encounters.',caption:'Four new encounters need predictions.',view:'table',note:'16 context rows · 4 queries'},
 {id:'embed',title:'A number becomes a vector.',caption:'One representation for every cell.',view:'embed',note:'96 coordinates per cell'},
 {id:'same-value',title:'Same value.<br>Same vector?',caption:'Is every brown = 0 embedding identical?',view:'embeddingQuestion',note:'In context rows and query rows—before and after attention?'},
 {id:'same-value-answer',title:'Initially, yes.',caption:'Attention makes it depend on the encounter.',view:'embeddingAnswer',note:'Here, lie down = 0 starts with that same vector too.'},
 {id:'features',title:'First, across the columns.',caption:'The percentages are attention weights for updating the target embedding from the cells in this row.',view:'features',note:'Feature attention · block 1 · head 1'},
 {id:'rows',title:'Then, across the rows.',caption:'Read the labeled encounters.',view:'rows',note:'Block 1 · head 1'},
 {id:'values',title:'The values carry information.',caption:'Attention chooses the mixture.',view:'values',note:'Brown · lie down query · block 1 · head 1'},
 {id:'repeat',title:'Refine. Repeat.',caption:'The table passes through three blocks.',view:'repeat',note:'Feature attention · row attention · MLP'},
 {id:'decode',title:'Read the four answers.',caption:'Decode the query-target vectors.',view:'decode',note:'Probability of survival'},
 {id:'shuffle',title:'Shuffle the labels.',caption:'Keep the encounters and network fixed.',view:'intervention',condition:'shuffled',note:'The number of survivors stays the same'},
 {id:'embeddings',title:'The final vector changes.',caption:'Follow the same query through both runs.',view:'comparison',condition:'shuffled',note:'Brown bear · lie down'},
 {id:'flip',title:'Reverse the labels.',caption:'Same encounters. Opposite outcomes.',view:'comparison',condition:'flipped',note:'The network weights stay fixed'},
 {id:'zero',title:'No survivors in context.',caption:'Set all sixteen observed labels to zero.',view:'intervention',condition:'allzero',note:'The four query outcomes remain hidden'},
 {id:'zero-vector',title:'Different evidence. Different output.',caption:'Inspect the final representation.',view:'comparison',condition:'allzero',note:'Brown bear · lie down'},
 {id:'attention-changes',title:'Weights and values can change.',caption:'Look at both parts of the mixture.',view:'attentionComparison',condition:'allzero',note:'Block 3 · head 1'},
 {id:'performance',title:'Test on new encounters.',caption:'Measure what the trained model learned.',view:'performance',note:'Held-out simulations · 16 context rows'}
];
