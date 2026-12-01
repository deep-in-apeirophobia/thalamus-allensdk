# Allen Visual Behavior datasets (task-based) in recent neuroscience and computational neuroscience literature

Scope: Visual Behavior Neuropixels (VBN), Visual Behavior Optical Physiology (VBO, 2-photon), plus a few Visual Coding Neuropixels (VCN) papers on behavioral state. Searched 2026-11-01. "Verified" means the dataset was confirmed from the abstract, methods, or full text. "Partly verified" means the dataset name came only from a search-engine snippet of the full text, not from a page I read.

## Annotated paper list (objective): which papers analyze these datasets, how, and what they found

### Takeaway
I found 17 papers that analyze VBN or VBO (14 from 2023-2026, 3 older anchors) and 3 papers that use VCN for behavioral state. Most of the 2023-2026 work on predictive processing and cell types comes from the Allen Institute itself (Garrett, Piet, Ito, Aitken, Bennett, Najafi). External groups mostly use VBN as a large spike-train benchmark for statistical physics and information theory (kinetic Ising, entropy production, criticality, copulas, statistical complexity). Nitzan & Buzsáki (Science Advances 2025) is the main external biology paper.

### Cited Findings

**A. Official dataset papers and Allen resources**

1. **Bennett, Gale, Heller, Ramirez, Belski, ... Olsen (2026). "Map of spiking activity underlying change detection in the mouse visual system." *Cell* 189(15):4775-4791.e13.** Dataset: VBN (official dataset paper). Verified.
   - Records more than 75,000 high-quality units from 54 mice with Neuropixels across thalamus, cortex and midbrain during image change detection. Maps sensory and motor coding by area, layer and cell type — [PubMed 42419303](https://pubmed.ncbi.nlm.nih.gov/42419303/); DOI [10.1016/j.cell.2026.06.025](https://doi.org/10.1016/j.cell.2026.06.025); preprint [bioRxiv 10.1101/2025.10.17.683190](https://www.biorxiv.org/content/10.1101/2025.10.17.683190v1) (posted 2025-10-19).
   - Modulation by task engagement increases along the thalamocortical hierarchy and is strongest in the midbrain — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42419303/)
   - Novel images recruit an expanded cortical population and modulate late cortical responses but not thalamic ones. The preprint attributes this to delayed recurrent activity — [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.17.683190v1)
   - Population decoding plus optogenetics identify a critical decision window. The results are "consistent with" mice using an adaptation-based strategy rather than an image-comparison strategy — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42419303/)
   - Seen only in search snippets of the preprint full text: the higher-order visual thalamic nucleus LP "led all areas" in change detection, which the authors link to LP's proposed role in amplifying L2/3 prediction errors. A "stimulus-suppressed" cluster was inhibited by images and ramped during inter-stimulus intervals and omissions — [bioRxiv PDF](https://www.biorxiv.org/content/biorxiv/early/2025/10/19/2025.10.17.683190.full.pdf)
   - NWB files are on S3 and DANDI. Analysis code is in the AllenInstitute "VBN-Manuscript" GitHub repo (per a search summary of the Cell page) — [Cell](https://www.cell.com/cell/fulltext/S0092-8674(26)00745-2)

2. **Garrett, Groblewski, Piet, Ollerenshaw, Najafi, ... Mihalas, Arkhipov, Koch, Olsen (2023, v2 later). "Stimulus novelty uncovers coding diversity in visual cortical circuits." bioRxiv.** Dataset: VBO (de facto dataset paper). Verified.
   - Analysis subset: 66 mice, 202 imaging sessions, 134 FOVs, 14,495 cells (12,826 Exc, 468 Sst, 1,201 Vip), in V1 (VISp) and LM (VISl). Multiplane sessions image up to 8 planes (2 areas × 4 depths). Lines: Slc17a7-IRES2-Cre;Camk2a-tTA;Ai93, Sst-IRES-Cre;Ai148, Vip-IRES-Cre;Ai148 (GCaMP6f) — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
   - Session types are Familiar (last familiar session, after about 21 ± 14 sessions on the familiar set), Novel (first exposure to a new image set) and Novel+ (re-exposure) — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
   - Method: kernel-regression encoding model (GLM) whose features are convolved with learned kernels. Features: images and changes, omissions, behavior (running, pupil, licking), task (hits, misses, rewards). Dropout refits give each feature group a "coding score" (its unique explained variance). Cells are then clustered on coding scores across the three experience levels: 10 Exc, 5 Sst and 10 Vip clusters — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
   - Exc: larger image responses and better change decoding with novelty, reduced omission responses. Sst: strongly reduced stimulus responses with novelty, and the least functional diversity. Vip: driven by images only in novel sessions. Omission activity carries no image-specific information. The population pattern is "consistent with" Vip-Sst disinhibition. The study is observational — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
   - The abstract says Vip clusters encode novel stimuli, omissions of familiar stimuli, or behavioral features. Sst clusters encode either familiar or novel stimuli. Some Exc clusters co-cluster with specific Vip or Sst clusters — [search summary of preprint](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v1)
   - An aggregator lists a 2025 version titled "Stimulus novelty uncovers coding diversity in survey of visual cortex". I could not confirm a journal — [OUCI listing](https://ouci.dntb.gov.ua/en/works/42wGmV8l/); [bioRxiv PDF with that title](https://www.biorxiv.org/content/10.1101/2023.02.14.528085.full.pdf)

3. **Allen technical whitepapers and portal.** The portal reports VBN at about 200,000 units from 153 sessions, with epochs for active behavior, RF mapping, passive replay and optotagging. It reports VBO at 34,619 neurons across 551 imaging sessions, with the same neurons tracked across days. Image sets G and H each hold 8 natural images, 2 of which are shared — [brain-map.org VBN page](https://brain-map.org/circuits-behavior/visual-behavior-neuropixels). Whitepapers: [VBN technical whitepaper (PDF)](https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/691cd5932e9982f63e2beaf6_visualbehaviorneuropixels_technicalwhitepaper.pdf); [VB 2P technical whitepaper (PDF)](https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/691cd63554d8a325ce0fa903_visual_behavior_2p_technical_whitepaper_compressed.pdf) (I did not read the whitepaper PDFs).
   - VBN task details from the SWDB 2026 Data Book. Up to 6 probes recorded at once. Areas: VISp, VISl, VISal, VISrl, VISam, VISpm, LGd, LP, hippocampus and midbrain. Genotypes: WT, Sst-IRES-Cre;Ai32 and Vip-IRES-Cre;Ai32, with ChR2 optotagging at the end of each session. Each image is shown for 250 ms, followed by 500 ms of gray. Nominal omission probability is 5%, but the actual rate is about 3%. Changes, pre-change images and post-omission images are never omitted. The passive replay is frame-for-frame with the lick spout retracted. Training follows three trajectories (G→H, G→G, H→G) — [SWDB Data Book](https://allenswdb.github.io/physiology/ephys/visual-behavior/VB-Neuropixels.html)
   - The VBO AllenSDK docs (an older release) list 82 mice, 3,021 behavior training sessions and 551 imaging sessions — [AllenSDK VBO docs](https://allensdk.readthedocs.io/en/latest/visual_behavior_optical_physiology.html)

4. **[Older anchor] Groblewski, Ollerenshaw, et al. (2020). "Characterization of learning, motivation, and visual perception in five transgenic mouse lines expressing GCaMP in distinct cell populations." *Front. Behav. Neurosci.*** This is the behavior and training paper behind the Visual Behavior pipeline. It describes automated progression through stages of increasing difficulty — [PMC7324787](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7324787/); DOI [10.3389/fnbeh.2020.00104](https://www.frontiersin.org/journals/behavioral-neuroscience/articles/10.3389/fnbeh.2020.00104/full). The preprint title gives the headline result: "Similar visual perception in GCaMP6 transgenic mice despite differences in learning and motivation" — [bioRxiv 10.1101/2020.02.18.954990](https://www.biorxiv.org/content/10.1101/2020.02.18.954990.full.pdf). The portal cites it for the task diagram — [brain-map.org](https://brain-map.org/circuits-behavior/visual-behavior-neuropixels)

5. **[Older anchor] Garrett et al. (2020). "Experience shapes activity dynamics and stimulus coding of VIP inhibitory cells." *eLife* 9:e50340.** The brief dated this 2023. The eLife paper is 2020; the 2023 Garrett paper is the bioRxiv preprint in item 2. It reports that VIP cells ramp during omissions, and that unlike typical predictive signals the ramp continues past the expected stimulus time — [eLife 50340](https://elifesciences.org/articles/50340). It used Visual Behavior-pipeline 2P data. I did not verify whether those sessions are part of the public VBO release.

**B. Cell types, novelty, omissions and circuit models**

6. **Piet, Ponvert, Ollerenshaw, Garrett, Groblewski, Olsen, Koch, Arkhipov (2024). "Behavioral strategy shapes activation of the Vip-Sst disinhibitory circuit in visual cortex." *Neuron* 112(11):1876-1890.e4.** Dataset: VBO, behavior from imaging sessions. Verified — DOI [10.1016/j.neuron.2024.02.008](https://doi.org/10.1016/j.neuron.2024.02.008); [PMC11156560](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560); [bioRxiv 10.1101/2023.04.28.538575](https://www.biorxiv.org/content/10.1101/2023.04.28.538575.full.pdf)
   - Model: dynamic logistic regression fit with PsyTrack. The probability of starting a lick bout on image t is p = 1/(1+exp(-β_t·x_t)). Weights follow a Gaussian random walk β_{k,t+1} = β_{k,t} + η, with η ~ N(0, σ_k²). Each σ_k is chosen by maximizing evidence, and weights are taken as MAP estimates.
   - Regressors: bias, visual (1 on changes), omission, post-omission, and timing. Timing is a fixed sigmoid of images since the last bout, y(t) = 1/(1+(t/4)^(-5)). Bouts are defined by a 700 ms inter-lick interval. Mean cross-validated AUC is 0.83. The "strategy index" is the difference in evidence lost when the visual or the timing regressor is removed — [PMC11156560](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
   - Engagement is a threshold on smoothed rates: reward rate above 1/120 s or lick-bout rate above 1/10 s (Gaussian smoothing, SD 60 images). The thresholds were chosen by visual inspection — [PMC11156560](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
   - Mice mix visual-comparison and timing strategies. Strategy preference is stable within a mouse and emerges over training. In visual-strategy sessions, Vip cells are more active between images, ramp more during omissions and are more active before hits. Sst activity is lower after hits. Exc hit responses are larger, and only visual-strategy Exc cells separate hits from misses. Engagement effects are minimal. Neural n: Exc 8,619 cells (9 mice), Sst 470 (6 mice), Vip 1,239 (9 mice). Behavior n is reported as 376 sessions in one place and 382 in another — [PMC11156560](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)

7. **Ito, Piet, Bennett, Durand, Belski, Garrett, Olsen, Arkhipov (2024). "Coordinated changes in a cortical circuit sculpt effects of novelty on neural dynamics." *Cell Reports* 43(9):114763.** Dataset: VBN, with optotagged Sst and Vip units and waveform-split putative PV and Exc units. Connectivity constraints come from Allen multipatch synaptic physiology and MICrONS cell densities. Verified — DOI [10.1016/j.celrep.2024.114763](https://doi.org/10.1016/j.celrep.2024.114763); [PMC11563561](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)
   - Model: a 4-population (L2/3 Exc, PV, SST, VIP) stabilized supralinear network, driven by L4 Exc activity as input. Each population has leaky rate dynamics with a rectified power-law input-output function. The loss is weighted squared error to the PSTHs plus a penalty for deviating from data-derived connectivity. About 100,000 gradient fits from random starts yielded 27,402 accepted familiar solutions and 795 accepted novel solutions, analyzed with PCA and LDA.
   - Results: with novelty most connections weaken, especially within Exc and PV. VIP→SST strengthens and SST→VIP weakens, so inhibitory control shifts from SST toward VIP. The familiar network shows a paradoxical PV response (inhibition-stabilized) and the novel network does not. The novel network has higher gain but saturates earlier, which trial-by-trial Exc and PV data support. No single parameter explains novelty; LDA separates the two conditions perfectly. VIP n is very small (6 familiar, 5 novel units) — [PMC11563561](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)

8. **Aitken, Campagnola, Garrett, Olsen, Mihalas (2024). "Simple synaptic modulations implement diverse novelty computations." *Cell Reports* 43(5):114188.** Dataset: VBO responses used as fitting targets. The search snippet names the data source as the Visual Behavior 2P portal. Partly verified — DOI [10.1016/j.celrep.2024.114188](https://doi.org/10.1016/j.celrep.2024.114188); [Cell Reports](https://www.cell.com/cell-reports/fulltext/S2211-1247(24)00516-3); [bioRxiv 10.1101/2023.08.16.553635](https://www.biorxiv.org/content/10.1101/2023.08.16.553635.full.pdf); earlier preprint title "Familiarity-modulated synapses model visual cortical circuit novelty responses" ([ResearchGate](https://www.researchgate.net/publication/373230584_Familiarity-modulated_synapses_model_visual_cortical_circuit_novelty_responses/fulltext/64e171e5caf5ff5cd0c770ec/Familiarity-modulated-synapses-model-visual-cortical-circuit-novelty-responses.pdf))
   - Model: "familiarity-modulated synapses" (FMS). These are multiplicative, unsupervised synaptic modulations that depend on presynaptic, or pre- and postsynaptic, activity. They sit in an E/SST/VIP rate circuit whose connectivity comes from multipatch synaptic physiology and whose cell counts come from in situ hybridization. FMS detect novelty in a single forward pass. The model is fit to absolute, contextual and omission novelty effects and reproduces within-class functional diversity, which gives testable connectivity predictions — [search summary](https://www.biorxiv.org/content/10.1101/2023.08.16.553635.full.pdf). I could not read the equations because the full-text fetch failed.

9. **Najafi, Russo, Lecoq (2025). "Unexpected events trigger task-independent signaling in VIP and excitatory neurons of mouse visual cortex." *iScience* 28(2):111728.** Dataset: VBO multiplane, familiar sessions. Exc: 24 sessions from 8 mice. SST: 22 sessions from 6 mice. VIP: 24 sessions from 9 mice. Imaging at 4 depths in V1 and LM. Verified — DOI [10.1016/j.isci.2024.111728](https://doi.org/10.1016/j.isci.2024.111728); [PMC11787536](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/); preprint [bioRxiv 10.1101/2024.05.15.594366](https://www.biorxiv.org/content/10.1101/2024.05.15.594366.full.pdf)
   - Methods: tensor component analysis (TCA, 5 components, 100 runs) on inferred spikes. Trial-shuffled controls isolate task-independent signal. Spearman noise correlations within and across layers and areas. Median splits on pupil and running.
   - Results: images drive Exc and SST cells, and SST responses are the most robust. Omissions drive VIP cells in all layers and areas. VIP coactivation rises after omissions, especially in superficial layers. Shuffling reduces the omission components mostly in superficial VIP cells, so omission signals carry substantial task-independent (context) information. Running affects VIP omission components more than pupil does. The authors read VIP activity as a general "surprise" signal — [PMC11787536](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)

10. **Nitzan & Buzsáki (2025). "Diversity of omission responses to visual images across brain-wide regions." *Science Advances* 11(21):eadv5651.** Dataset: VBN, active and passive blocks. Verified — DOI [10.1126/sciadv.adv5651](https://doi.org/10.1126/sciadv.adv5651); [PMC12094227](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)
    - Methods: PSTHs and z-scored rate changes. Linear vs. sigmoid fits with 8-fold cross-validated R², plus a ramping index. Inter-area ridge regression and CCA. Linear SVM decoding of image identity from spikes and LFP. CSD. k-means clustering (elbow and gap statistic) checked with a small CNN. Cross-correlogram monosynaptic connectivity. No GLM.
    - Results: visual cortex shows no time-locked omission spiking. Its rates ramp linearly through the omission, which can mimic an "omission response" when compared with the preceding interval. The omitted image cannot be decoded (chance level) from spikes, LFP or CSD. None of 5,802 tuned neurons responded differently to omission of their preferred image. DG, CA3, CA1, subiculum, MG and some subcortical nuclei show step-like changes at the expected image time that persist until the next image. Hippocampal–visual correlations are higher during omissions. Running slows about 0.5 s after an omission, licking is unchanged, and the pupil constricts slightly. Ramps are steeper after novel images. The authors favor OFF/rebound responses plus temporal expectation over template reinstatement, and propose the hippocampus as a "sentinel" for deviations.
    - Sample-size reporting is inconsistent: the Methods say 53 mice, while figures say 96-98 sessions and "98 mice" — [PMC12094227](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)

11. **Sharafeldin & Choi (2025). "Cell-type-specific encoding of prediction and reward in cortical microcircuits during novelty detection." bioRxiv (Georgia Tech, School of Mathematics).** Dataset: VBO used as the experimental benchmark. The page states that all experimental data come from the VB 2P dataset (Garrett et al. 2023). Verified that VBO is used; I could not tell whether it is used for fitting or only for qualitative comparison — [bioRxiv 10.1101/2025.05.13.653877](https://www.biorxiv.org/content/10.1101/2025.05.13.653877v1)
    - Model: a normative microcircuit that combines energy-efficient predictive coding with reinforcement learning, assigning algorithmic roles to interneuron classes. It reproduces Exc, VIP and SST novelty effects. Ablating the VIP-SST motif shows that it balances energy efficiency against representational capacity. Adaptation and Hebbian learning explain contextual novelty but not absolute or omission novelty — [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.05.13.653877v1). The equations were not on the abstract page.

12. **[Older anchor] Aitken, Garrett, Olsen, Mihalas (2022). "The geometry of representational drift in natural and artificial neural networks." *PLOS Comput Biol*.** Uses the Allen Brain Observatory (Visual Coding) and VB 2P data to characterize drift across sessions in V1. Drift resembles dropout-like noise in artificial networks — DOI [10.1371/journal.pcbi.1010716](https://doi.org/10.1371/journal.pcbi.1010716); [PMC9731438](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9731438/)

**C. Statistical-physics, information-theory and ML methods papers on VBN**

13. **Ishihara & Shimazaki (2025). "State-space kinetic Ising model reveals task-dependent entropy flow in sparsely active nonequilibrium neuronal dynamics." *Nature Communications* 16:10852.** Dataset: VBN. 37 mice, V1, 750 ms after image onset in 10 ms bins, top 80 neurons by rate, three familiar images, active vs. passive. Verified — [arXiv 2502.15440](https://arxiv.org/abs/2502.15440); [arXiv HTML v3](https://arxiv.org/html/2502.15440v3)
    - Model: logistic spiking with time-varying fields θ_i,t and couplings θ_ij,t to the previous bin. Parameters follow a Gaussian random walk. Inference uses Laplace-approximation filtering and smoothing with EM. Entropy flow σ_t = Σ p(x_t, x_{t-1}) log[p(x_t|x_{t-1}) / p(x_{t-1}|x_t)] is computed with a mean-field approximation.
    - Results: during engagement, firing is lower and sparser but couplings are more variable. Coupling asymmetry exceeds shuffle only in the active condition. Higher-d′ mice show more coupling-related entropy flow per spike, which the authors read as more efficient computation — [arXiv HTML](https://arxiv.org/html/2502.15440v3)

14. **Aguilera, Ito, Kolchinsky (2026). "Inferring entropy production in many-body systems using nonequilibrium maximum entropy." *Phys. Rev. Lett.* 136:077101.** Method: nonequilibrium MaxEnt with convex duality gives trajectory-level entropy production (EP) and lower bounds on average EP from spatiotemporal correlations alone. It is demonstrated on a 1000-spin model and "a large neural spike-train dataset" — [arXiv 2505.10444](https://arxiv.org/abs/2505.10444). Partly verified: a search snippet of the full text says recordings from 81 mice across 103 sessions and cites the Allen VBN whitepaper — [arXiv HTML](https://arxiv.org/html/2505.10444v1)

15. **Cambrainha, Castro, Gollo, Carelli, Copelli (2026). "Hierarchical organization of critical brain dynamics." arXiv.** Method: phenomenological renormalization group applied to spiking in mouse visual cortex and hippocampus during a visual task. Criticality exponents vary systematically along the anatomical hierarchy; static and dynamic exponents trend in opposite directions. Task engagement strongly modulates the exponents. During engagement, cross-region correlations of criticality markers are enough to reconstruct the hierarchy — [arXiv 2604.21832](https://arxiv.org/abs/2604.21832). Partly verified: a search snippet says it uses VBN to relate functional and structural connectivity.

16. **de Paula, Jungmann, Fontenele, Aguiar, Carelli, Matias, Copelli, de Vasconcelos (2025). "Revealing stimulus-dependent dynamics through statistical complexity." arXiv.** Analyzes visual cortex, hippocampus, thalamus and midbrain across natural images, blank screens during the task, and spontaneous activity. The CV does not separate the three conditions; statistical complexity does — [arXiv 2512.05007](https://arxiv.org/abs/2512.05007). Partly verified: a search snippet says it uses the VBN active-behavior epoch, split into 36 non-overlapping 100 s windows.

17. **Safaai & Marin Vargas (2026). "Dynamic Vine Copulas: Detecting and Quantifying Time-Varying Higher-Order Interactions." arXiv (stat.ML).** The abstract confirms VBN. Comparing a full vine with its 1-truncated version on held-out data gives a reproducible, time-indexed higher-order (conditional) cross-area dependence that vanishes under a decorrelated null. A search snippet gives the scale as 16 sessions from 8 mice and 5 visual areas, about 4.6k presentations per session — [arXiv 2605.03061](https://arxiv.org/abs/2605.03061)

18. **"SΩI: Score-based O-INFORMATION Estimation" (2024).** Score-based estimator of O-information (synergy vs. redundancy). A search snippet says its appendix describes VBN preprocessing (six visual regions, unit-quality criteria) — [arXiv 2402.05667](https://arxiv.org/abs/2402.05667). Partly verified. I did not open the page, so authors are omitted.

**D. Visual Coding Neuropixels (passive) papers on behavioral state**

19. **[Older anchor] Siegle et al. (2021). "Survey of spiking in the mouse visual system reveals functional hierarchy." *Nature*.** The VCN dataset paper — DOI [10.1038/s41586-020-03171-x](https://doi.org/10.1038/s41586-020-03171-x); [PMC10399640](https://pmc.ncbi.nlm.nih.gov/articles/PMC10399640/)

20. **Akella, Ledochowitsch, Siegle, Belski, Denman, ... Jia (2025). "Deciphering neuronal variability across states reveals dynamic sensory encoding." *Nature Communications*.** Dataset: VCN (passive, 30 s natural movie). Verified — DOI [10.1038/s41467-025-56733-w](https://doi.org/10.1038/s41467-025-56733-w); [PMC11839951](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839951/)
    - Model: an HMM on Hilbert envelopes of LFP band power (theta, beta, low and high gamma; 6 areas × 3 depths) finds 3 states (high-frequency, intermediate, low-frequency) lasting about 1.5 s each. A state-conditioned Poisson GLM splits single-unit variance into stimulus (about 20%), behavior (about 12%) and internal activity (about 12%), with about 27% explained in total. Ridge regression on population activity explains about 53%, with internal activity the largest predictor (about 41%).
    - Results: the high-frequency state coincides with larger pupils and more movement. Pupil and face motion carry more information about state than running does. Stimulus-driven variability decreases along the hierarchy (stimulus-driven units fall from about 40% in V1 to about 21% in AM), while behavior-driven units increase — [PMC11839951](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839951/)

21. **[Older anchor] Sadeh & Clopath (2022). "Contribution of behavioural variability to representational drift." *eLife*.** Uses Allen Brain Observatory (Visual Coding) data. Behavioral variability such as pupil size and running speed contributes substantially to representational change across repeats — [eLife 77907](https://elifesciences.org/articles/77907.pdf). The description comes from a search summary; I did not reread the paper.

### Inferences
- The VB datasets have a small core of Allen papers with mechanistic models: Piet (behavior model), Ito (SSN fit), Aitken (plasticity model) and Garrett (GLM coding scores). Around that core sits a growing set of external "methods-on-big-data" papers that treat VBN as a benchmark for spike-train statistics. External biology papers are rare; Nitzan & Buzsáki is the clearest.
- The Allen-internal papers are tightly linked. The Garrett coding scores feed the Piet strategy analyses, and Ito and Aitken take their fitting targets from the same novelty and omission effects. A student who reproduces one pipeline (for example the Garrett GLM or the Piet PsyTrack model) gets reusable infrastructure for all of them.
- Quantitative modeling of the VB behavior data with standard mathematical-neuroscience tools appears to be an open niche. These include GLM-HMM latent states, normative hazard-rate or Bayesian change-point observers, and RL fits across thousands of training sessions.

### Gaps
- I could not confirm a journal version of Garrett et al. (VBO dataset paper) as of 2026-11. Only the bioRxiv preprint and an aggregator listing of a retitled 2025 version were found.
- I did not read the two technical whitepaper PDFs. Their exact reported counts and QC criteria are therefore not in these notes.
- Checked and excluded because they do not analyze VB data: Hinojosa et al. 2026 (Sussex, own 2P data; [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.24.713929v1.full)). Smith et al. 2026 "layered surprise cascades" (uses VCN full-field flashes, not VB; [arXiv 2608.05481](https://arxiv.org/abs/2608.05481)). "Intrinsic interval timing, not temporal prediction..." (own 2P data; [bioRxiv 2025.09.11.673960](https://www.biorxiv.org/content/10.1101/2025.09.11.673960v1.full.pdf)). Price et al. 2023 Cereb Cortex (own data; [doi](https://dx.doi.org/10.1093/cercor/bhad163)).
- Dataset could not be determined: QuantFormer ([arXiv 2412.07264](https://arxiv.org/abs/2412.07264)) says only "the Allen dataset" (2P). "Beyond Black Boxes" ([arXiv 2506.14014](https://arxiv.org/abs/2506.14014)) says only "calcium imaging of mouse visual cortex". The Sci Data hippocampal sharp-wave-ripple dataset curated from public Neuropixels data ([Sci Data](https://www.nature.com/articles/s41597-025-06115-0)) was paywalled or redirected, so I could not check whether it includes VBN.
- I did not run a full Google Scholar "cited by" sweep, so other external VBO/VBN papers probably exist.

## Predictive coding, prediction error, omissions, expectation, adaptation and novelty/familiarity

### Takeaway
Omissions and novelty are the main uses of these datasets. The evidence now splits. 2P work (Garrett 2020/2023, Najafi 2025, Piet 2024) shows Vip cells ramping or activating during omissions and responding to novel images. VBN spiking (Nitzan & Buzsáki 2025) finds no image-specific omission response in visual cortex, only linear ramps, while hippocampus and nonvisual thalamus show step-like omission responses. The VBN dataset paper favors an adaptation-based account of change detection over image comparison.

### Cited Findings
- Vip omission ramps continue past the expected stimulus time — [Garrett et al. 2020 eLife](https://elifesciences.org/articles/50340)
- Omission-evoked activity in VBO carries no image-specific information. Novelty reduces Exc omission responses and Vip omission decoding — [Garrett et al. bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
- VIP coactivation rises after omissions, especially in superficial layers, and is largely task-independent (context-related) — [Najafi et al. 2025 iScience](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)
- In VBN visual cortex, omissions produce linear ramps and no time-locked or image-specific response (none of 5,802 tuned neurons). Hippocampus, MG and some subcortical nuclei show step-like responses at the expected time. Ramps are steeper after novel images, which suggests they reflect the aftereffect of the preceding image — [Nitzan & Buzsáki 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)
- Novelty modulates late cortical but not thalamic responses. Mice use an adaptation-based rather than comparison-based strategy ("consistent with"). LP leads change signals (from a preprint snippet) — [Bennett et al. 2026 Cell](https://pubmed.ncbi.nlm.nih.gov/42419303/); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.17.683190v1)
- In VBN, novelty increases Exc, PV and VIP responses, flips VIP from image-suppressed to image-driven, and reduces VIP omission ramping — [Ito et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)
- A predictive-coding plus RL microcircuit reproduces VBO novelty effects. Adaptation and Hebbian learning alone explain contextual but not absolute or omission novelty — [Sharafeldin & Choi 2025](https://www.biorxiv.org/content/10.1101/2025.05.13.653877v1)
- Familiarity-modulated synapses reproduce absolute, contextual and omission novelty effects in an E/SST/VIP circuit — [Aitken et al. 2024](https://www.biorxiv.org/content/10.1101/2023.08.16.553635.full.pdf)
- Context outside VB: a 2025 preprint argues that ramps after omissions reflect intrinsic interval timing rather than temporal prediction (own data) — [bioRxiv 2025.09.11.673960](https://www.biorxiv.org/content/10.1101/2025.09.11.673960v1.full.pdf). Price et al. 2023 interpret VIP pre-stimulus ramps as predictive (own data) — [Cereb Cortex](https://dx.doi.org/10.1093/cercor/bhad163)

### Inferences
- The 2P and Neuropixels results may conflict because of measurement differences. Calcium indicators low-pass filter spiking, so a slow ramp can look like an "omission response". VBN also identifies only Sst and Vip by optotagging (PV and Exc are waveform guesses), and VBO and VBN sample different layers. A model that maps spiking ramps through a GCaMP kernel could test whether the two datasets are actually compatible.
- "Ramp vs. prediction error" is a well-posed model-comparison problem. Candidate models are a timing or hazard model (rates rise with elapsed time since the last image), a rebound/OFF-adaptation model, and a template-reinstatement model. The VB data contain the conditions needed to separate them: omissions, novel vs. familiar images, and active vs. passive replay.

### Gaps
- I found no paper fitting an explicit hierarchical predictive-coding network (Rao-Ballard style) directly to VBN spiking across areas.
- The Bennett et al. Cell paper's omission analyses and the exact timing of its decision window were not visible in the abstract.

## Cell-type-specific roles (Exc/Sst/Vip), disinhibition, and circuit models fit to the data

### Takeaway
Every study here finds the same pattern: novelty and the visual strategy go with more Vip and less Sst activity. That is consistent with Vip→Sst→Exc disinhibition. No study tests it causally with these datasets. Two Allen papers build circuit models on the data: Ito 2024 (4-population SSN fit to VBN PSTHs under connectivity priors) and Aitken 2024 (plasticity-based FMS model fit to VBO novelty effects).

### Cited Findings
- Sst cells show the least coding diversity (5 clusters vs. 10 for Exc and Vip). Vip cells respond to images only in novel sessions. Exc clusters co-cluster with specific Vip or Sst clusters — [Garrett et al. bioRxiv](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
- In visual-strategy sessions Vip activity rises (between images, during omissions, before hits) and Sst activity falls after hits. This is read as stronger Vip-Sst disinhibition — [Piet et al. 2024 Neuron](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
- SSN fit: novelty weakens most connections, strengthens VIP→SST and weakens SST→VIP. The familiar network is inhibition-stabilized (paradoxical PV response) and the novel network is not. The key factor is the relative E/I balance of inputs, not any single pathway — [Ito et al. 2024 Cell Reports](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)
- FMS model: multiplicative, activity-dependent synaptic modulation, with connectivity from multipatch physiology — [Aitken et al. 2024 Cell Reports](https://www.cell.com/cell-reports/fulltext/S2211-1247(24)00516-3)
- Normative model: ablating the VIP-SST motif trades energy efficiency against representational capacity — [Sharafeldin & Choi 2025](https://www.biorxiv.org/content/10.1101/2025.05.13.653877v1)
- VIP omission signals differ by layer. Deep V1 VIP is more tied to omissions themselves, while superficial VIP mixes omission with context — [Najafi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)
- VBN has Sst and Vip optotagging (ChR2 via Ai32) at the end of each session — [SWDB Data Book](https://allenswdb.github.io/physiology/ephys/visual-behavior/VB-Neuropixels.html)

### Inferences
- The Ito SSN reports a whole family of good solutions (27,402 accepted familiar fits), so the connectivity is non-identifiable without priors. Sloppiness and identifiability analysis, or Bayesian posterior inference over SSN parameters (for example simulation-based inference), would be a natural mathematical extension.
- No study fits a single model jointly to VBO (layer- and cell-resolved calcium) and VBN (spikes, optotagged) data, even though the two share task and image sets.

### Gaps
- The full equations of the Aitken FMS model were not retrieved because the fetch failed.
- I did not find PV-specific analyses. Neither dataset has genetically identified PV cells; VBN labels PV only by narrow waveform.

## Learning, behavioral strategy, engagement, arousal (running, pupil), licking/motor, choice coding, brain-wide distribution

### Takeaway
Piet et al. 2024 is the central behavior-modeling paper. Mice sit on a continuum between visual-comparison and timing strategies, the preference is stable within a mouse and emerges during training, and it predicts Vip/Sst activity. Brain-wide, Bennett et al. 2026 find engagement modulation strongest in the midbrain and increasing up the thalamocortical hierarchy. Running and pupil appear as covariates (Garrett GLM, Najafi median splits, Nitzan running slowdown after omissions). The richest behavioral-state modeling comes from VCN (Akella 2025).

### Cited Findings
- Strategy preference is stable within mice and emerges over training. Neural engagement effects are limited, possibly because the stimuli are high-contrast and salient, so near-threshold tasks are suggested — [Piet et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
- Engagement modulation increases from thalamus to cortex and is strongest in the midbrain — [Bennett et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42419303/)
- Running slows about 0.5 s after an omission, licking is unchanged and the pupil constricts slightly. Mice run about 3.6 km per session, which the authors flag as possibly stressful — [Nitzan & Buzsáki 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)
- Running affects VIP omission components more than pupil does — [Najafi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)
- The GLM includes running, pupil and licking kernels, and novelty changes coding of behavioral and task variables in a cell-class-specific, reversible way — [Garrett et al. bioRxiv](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
- In VBN, higher-performing mice (higher d′) show more coupling-related entropy flow per spike when engaged, and sparsification correlates with d′ — [Ishihara & Shimazaki 2025](https://arxiv.org/html/2502.15440v3)
- Task engagement modulates criticality exponents across visual cortex and hippocampus — [Cambrainha et al. 2026](https://arxiv.org/abs/2604.21832)
- Training pipeline anchor: transgenic lines differ in learning and motivation but not in visual perception — [Groblewski et al. 2020](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7324787/); [preprint title](https://www.biorxiv.org/content/10.1101/2020.02.18.954990.full.pdf)
- VCN behavioral state: LFP-HMM states align with pupil and face motion more than running. Behavior-driven units increase along the hierarchy — [Akella et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839951/)

### Inferences
- The thousands of behavior-only training sessions (4,787 per Garrett v2) are underused. I found no paper modeling learning trajectories across training stages, for example an RL or learning-rate model of how the timing vs. visual strategy weights emerge.
- In the Piet model, the timing regressor is a fixed sigmoid of images since the last lick. A normative alternative would derive it from the change-time distribution (images repeat 5-11 times before a change per [Nitzan & Buzsáki](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)) as a hazard rate. This would link the "timing strategy" to a Bayesian observer.

### Gaps
- I found no analysis of choice or lick-preparatory coding across VBN regions beyond the Bennett abstract (sensory and motor maps). Details were not visible.
- Within-session strategy switching is absent, so a task change would be needed to study it — [Piet et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)

## Methods used: GLMs, kernel regression, Bayesian observers, RL, HMM/GLM-HMM, state-space models

### Takeaway
Kernel-regression GLMs (Garrett), dynamic logistic regression (PsyTrack, Piet), state-space kinetic Ising (Ishihara & Shimazaki), SSN fitting (Ito), TCA (Najafi), and a predictive-coding plus RL microcircuit (Sharafeldin & Choi) are all applied to VB data. I found no GLM-HMM, Bayesian change-point observer, or trial-by-trial RL fit of VB behavior.

### Cited Findings
- Kernel-regression encoding model with dropout coding scores, then clustering — [Garrett et al.](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)
- PsyTrack dynamic logistic regression with Gaussian random-walk weights, evidence-optimized σ_k, cross-validated AUC 0.83 — [Piet et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
- State-space kinetic Ising with Laplace filtering and smoothing, EM, and mean-field entropy flow — [Ishihara & Shimazaki 2025](https://arxiv.org/html/2502.15440v3)
- Nonequilibrium MaxEnt EP estimation (partly verified as VBN) — [Aguilera et al. 2026](https://arxiv.org/abs/2505.10444)
- Phenomenological renormalization group (partly verified as VBN) — [Cambrainha et al. 2026](https://arxiv.org/abs/2604.21832)
- Dynamic vine copulas for higher-order interactions — [Safaai & Marin Vargas 2026](https://arxiv.org/abs/2605.03061)
- Statistical complexity vs. CV (partly verified as VBN) — [de Paula et al. 2025](https://arxiv.org/abs/2512.05007)
- 4-population SSN fit to PSTHs with connectivity priors, about 100k optimizations, PCA and LDA on the solutions — [Ito et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)
- TCA with trial-shuffle controls — [Najafi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)
- Ridge and CCA communication analyses, SVM decoding, k-means clustering — [Nitzan & Buzsáki 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)
- HMM on LFP plus state-conditioned Poisson GLM (VCN, not VB) — [Akella et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839951/)
- A search for GLM-HMM applied to VB lick behavior found only the method papers (Ashwood et al. 2022, IBL data) and an unrelated auditory-task HMM-GLM — [Ashwood 2022 PDF](https://pillowlab.princeton.edu/pubs/Ashwood2022_NatNeurosci.pdf); [Nat Commun 2026](https://www.nature.com/articles/s41467-026-71048-0)

### Inferences
- Piet's random-walk weights capture slow drift but not abrupt switches between engaged and disengaged states. A GLM-HMM over the same regressors (bias, change, omission, timing) is a direct, publishable extension. So is an input-output HMM where engagement is latent rather than thresholded at a reward rate of 1/120 s.
- A normative model is also missing: an ideal observer for change detection under adaptation, with change times from a known distribution. It would make the "adaptation-based strategy" claim of Bennett et al. quantitative.

### Gaps
- The search may have missed conference papers (NeurIPS, COSYNE abstracts) that apply latent-state behavior models to VB. COSYNE 2022 posters titled "novelty modulates neural coding" exist ([world-wide.org](https://world-wide.org/eposter/cosyne-22/novelty-modulates-neural-coding-yo03dzrs)), but I did not open them.

## Allen dataset papers and technical documentation: what they report

### Takeaway
VBN has an official peer-reviewed dataset paper (Bennett et al., Cell, July 2026) plus a technical whitepaper. VBO's dataset paper is still the Garrett et al. bioRxiv preprint (2023, v2), alongside a 2P technical whitepaper. Reported counts differ between sources because they count different subsets.

### Cited Findings
- VBN: about 200,000 units from 153 sessions (portal) — [brain-map.org](https://brain-map.org/circuits-behavior/visual-behavior-neuropixels). More than 75,000 high-quality units from 54 mice in the Cell paper — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42419303/). Nitzan & Buzsáki say 53 mice in their Methods but 96-98 sessions and "98 mice" elsewhere — [PMC12094227](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/). A snippet of the Aguilera et al. full text says 81 mice and 103 sessions — [arXiv](https://arxiv.org/html/2505.10444v1). The brief's own figure is 153 sessions from 81 mice, which matches the portal's session count and Aguilera's mouse count.
- VBO: 34,619 neurons in 551 imaging sessions (portal) — [brain-map.org](https://brain-map.org/circuits-behavior/visual-behavior-neuropixels). 82 mice, 3,021 training sessions and 551 imaging sessions (older AllenSDK docs) — [AllenSDK](https://allensdk.readthedocs.io/en/latest/visual_behavior_optical_physiology.html). 107 mice, 326 FOVs, 50,482 neurons and 4,787 training sessions (Garrett v2) — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full). One abstract version says "703 physiology and 4,782 training sessions from 107 mice" — [search summary of bioRxiv](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v1).
- Task facts: 250 ms image followed by 500 ms gray. The nominal omission rate is 5% but the realized rate is about 3%. The passive replay is frame-for-frame. Two of the 8 images in sets G and H are shared — [SWDB Data Book](https://allenswdb.github.io/physiology/ephys/visual-behavior/VB-Neuropixels.html)
- VBN data are on DANDI (dandiset 000713, cited in the Dynamic Vine Copulas paper) — [arXiv 2605.03061](https://arxiv.org/abs/2605.03061)

### Inferences
- When citing counts, state which subset is meant: the whole release, the passing-QC units, or the analysis subset. The 75k vs. 200k units gap is presumably QC filtering, but I did not confirm this.
- The 3% vs. 5% omission rate matters for any Bayesian or hazard model of omission expectation.

### Gaps
- The whitepaper PDFs were not read. The VBN whitepaper's unit QC thresholds and the VBO whitepaper's cell-matching and ROI-segmentation details are therefore not captured here.

## Open problems these papers point to

### Takeaway
The open problems in these papers concern what omission and novelty signals really are (prediction error, timing ramp, or adaptation rebound), what mechanism produces the circuit reconfiguration (plasticity vs. neuromodulation vs. top-down input), why mice adopt different strategies and where the timing strategy is computed, and how to get from correlational population averages to causal, cell-resolved models.

### Cited Findings
- The source of the hippocampal and subcortical omission signals is unidentified (nucleus reuniens is proposed). The authors suggest varying omission frequency and inter-stimulus interval. They also note that PV and pyramidal labels are guesses from waveforms — [Nitzan & Buzsáki 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12094227/)
- It is unknown why mice prefer one strategy (sensory ability, early exploration and genetics are suggested). Timing signals were not found in visual cortex, so the strategy may be computed subcortically. No within-session switching was seen. The Vip-Sst account is correlational, and the Sst sample is small (6 mice) — [Piet et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156560)
- The novelty-driven circuit changes have no identified mechanism (an unused pathway, plasticity or neuromodulation). L4 is treated as fixed input with no top-down drive. SST and VIP gain predictions are untested. The conclusions depend on the connectivity priors — [Ito et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11563561/)
- It is unclear whether omission signals are prediction errors or reflect co-occurring changes. Which task-independent features VIP cells carry is unknown (sensory context and body movements are suggested). Each cell type was recorded in separate mice — [Najafi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787536/)
- Adaptation and Hebbian learning cannot explain absolute or omission novelty, so another computational principle is needed — [Sharafeldin & Choi 2025](https://www.biorxiv.org/content/10.1101/2025.05.13.653877v1)
- The adaptation-based vs. image-comparison strategy is only "consistent with" the data — [Bennett et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42419303/)
- Garrett et al. describe the Vip-Sst mechanism as "consistent with" the data, not as causally tested — [bioRxiv v2](https://www.biorxiv.org/content/10.1101/2023.02.14.528085v2.full)

### Inferences (project ideas for a mathematical-neuroscience student)
- **Omission model comparison on VBN:** fit three models to single-unit and population omission activity: a hazard/timing ramp, an adaptation-rebound (OFF) model, and a predictive template. Use active vs. passive and familiar vs. novel as held-out tests. Nitzan's linear-vs-sigmoid fits are a simple baseline.
- **Latent-state behavior model:** GLM-HMM on Piet's regressors across VBO and VBN behavior, with engagement as a latent state. Test whether strategy is a mouse-level trait or a state.
- **Bayesian SSN inference:** replace Ito's multistart optimization with a posterior over connectivity (for example SBI or MCMC), then quantify which connections novelty identifiably changes.
- **Normative change detector:** derive the optimal lick policy under adaptation plus a known change-time distribution, and compare it with Bennett's decision window and Piet's visual/timing weights.
- **Calcium-spike bridge:** forward-model VBN optotagged Vip spikes through a GCaMP6f kernel to test whether VBO Vip "omission responses" and VBN ramps are the same phenomenon.

### Gaps
- None of the papers states a quantitative benchmark (for example a held-out log-likelihood target) for omission or novelty models. Model comparisons are therefore currently qualitative.
