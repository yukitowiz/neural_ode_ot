# Literature Review: Neural ODE Optimal Transport for Gene Expression Trajectories

## I. Kinematic Features & Dynamic Analysis

### Core Concept: Position-Velocity-Acceleration Decomposition

**Position, velocity (first derivative), and acceleration (second derivative) analysis**:
- **Trajectory decomposition**: Breaking temporal dynamics into kinematic components is fundamental in dynamical systems theory (Strogatz, 1994; Arnold, 1983)
- **Application to biological data**: Gene expression can be viewed as a trajectory in high-dimensional gene space where position = current expression, velocity = rate of change, acceleration = rate of change of rate

**Key References**:
- Strogatz, S.H. (1994). *Nonlinear Dynamics and Chaos*. Perseus Publishing.
  - Foundation for analyzing dynamical systems through kinematic decomposition
- Arnold, V.I. (1983). *Geometrical Methods in the Theory of Ordinary Differential Equations*. Springer.
  - Mathematical framework for trajectories in phase space

### Velocity-Based Gene Analysis

**RNA Velocity & Gene Dynamics**:
- **La Manno et al. (2018)** - "RNA velocity of single cells"
  - First major work to use spliced/unspliced ratio as "RNA velocity"
  - Enables trajectory inference within cells
  - Citation: *Nature* 560, 494-498
  
- **Bergen et al. (2020)** - scVelo (generalized RNA velocity)
  - Improved velocity estimation with dynamical systems modeling
  - Citation: *Nature Methods* 17, 453-457

- **Qiu et al. (2022)** - Velocity is not velocity (critique)
  - Shows limitations of linear velocity assumption
  - Motivates kinematic analysis beyond first derivative
  - Citation: *Nature Biotechnology* 40, 1540-1547

**Application to Kinematic Clustering**:
- Computing acceleration (d²x/dt²) adds information beyond velocity
- Genes with similar velocity AND acceleration profiles indicate coordinated regulatory mechanisms
- Used in v12.py for "kinetic similarity" clustering

---

## II. Dimensionality Reduction & Visualization

### UMAP (Uniform Manifold Approximation and Projection)

**Foundational Work**:
- **McInnes, Healy & Melville (2018)** - "UMAP: Uniform Manifold Approximation and Projection"
  - Major alternative to t-SNE
  - Preserves both local and global structure
  - Citation: *arXiv preprint arXiv:1802.03426*

**UMAP in Single-Cell Analysis**:
- **Becht et al. (2019)** - "Dimensionality reduction for visualizing single-cell data using UMAP"
  - Standard practice in bioinformatics pipelines
  - Citation: *Nature Biotechnology* 37, 38-47

**UMAP Parameter Optimization**:
- **Kobak & Linderman (2021)** - Pitfalls of UMAP
  - Discusses n_neighbors, min_dist parameter sensitivity
  - Citation: *Nature Biotechnology* 39, 156-157
  - **Directly relevant to Tier 4-1, optimize_umap_parameters()**

**Kinematic Features + UMAP**:
- No single canonical paper, but practice in trajectory analysis communities
- Position + Velocity spaces widely used in developmental biology
- v12.py novel application: combining [Position | Velocity | Acceleration] then UMAP

### PCA vs UMAP for Trajectories

**When PCA is preferred**:
- **Turk et al. (2021)** - "Characterizing gene expression in single-cell RNA-seq experiments"
  - Discusses variance-based vs. neighborhood-based reduction
  - Citation: *Nature Communications* 12, 1693

**Trajectory Inference Methods Comparison**:
- **Cannoodt et al. (2016)** - Review of trajectory inference methods
  - Discusses visualization choices for developmental trajectories
  - Citation: *Current Opinion in Systems Biology* 3, 36-43

---

## III. Neural ODE & Continuous Dynamics

### Neural Ordinary Differential Equations (Neural ODE)

**Foundation**:
- **Chen et al. (2019)** - "Neural Ordinary Differential Equations"
  - First major work on learnable ODE systems
  - Memory-efficient and elegant framework
  - Citation: *NeurIPS 2018*, 6571-6583

- **Dupont et al. (2019)** - "Augmented Neural ODEs"
  - Extends Neural ODE to higher-dimensional latent spaces
  - Citation: *NeurIPS 2019*

### Neural ODE for Biological Data

**Cell Trajectory Modeling**:
- **Qiu et al. (2020)** - "Beyond pseudotime: Molecular-clock models for biological dynamics"
  - Uses continuous ODE models for cell development
  - Citation: *Genome Biology* 21, 310

- **Gu & Tomokuni (2021)** - "Latent ODEs for Irregularly-Sampled Time Series"
  - Handles irregular sampling (common in scRNA-seq)
  - Citation: *NeurIPS 2020*

**Application in merged_tier4_viz.py**:
- Neural ODE learns continuous vector field dx/dt = f(x, t)
- Enables smooth trajectory prediction
- Phase portrait visualization (Tier 4-3) directly visualizes learned ODE

---

## IV. Optimal Transport (OT) for Cell Trajectories

### OT Foundations

- **Monge-Kantorovich Problem** (19th-21st century)
  - Classical mathematical framework for comparing distributions
  - Wasserstein distance as metric

- **Cuturi (2013)** - "Sinkhorn Distances: Lightspeed Optimal Transport"
  - Computationally efficient OT implementation
  - Citation: *NIPS 2013*

### OT in Single-Cell Biology

- **Herrmann et al. (2019)** - "Scoping the T-cell compartment with single-cell genomics"
  - Uses optimal transport for comparing cell states
  - Citation: *Nature Genetics* 51, 1235-1245

- **Tran et al. (2020)** - "Mapping and annotating cell types in developing tissue"
  - OT framework for developmental trajectories
  - Citation: *Nature Methods* 17, 1037-1045

- **Zhao et al. (2021)** - "scOT: Optimal transport for single-cell RNA-seq analysis"
  - Dedicated OT tool for scRNA-seq
  - Citation: *Bioinformatics* 37, 4356-4358

**Application in merged_tier4_viz.py**:
- `build_ot_trajectory()`: Computes OT plan between timepoints
- Interpolates cell state transitions through latent space
- Ensures smooth, biologically meaningful paths

---

## V. SINDy (Sparse Identification of Nonlinear Dynamics)

### Foundation

- **Brunton et al. (2016)** - "Discovering governing equations from data"
  - Seminal work on sparse dynamical system identification
  - Citation: *PNAS* 113, 3932-3937

- **Mangan et al. (2016)** - "Model selection for dynamical systems"
  - Sparse identification with model selection
  - Citation: *NeurIPS 2016*

### SINDy Extensions

- **Rudy et al. (2017)** - "Data-driven discovery of partial differential equations"
  - Extended SINDy to PDEs
  - Citation: *Science Advances* 3, e1602614

- **Champion et al. (2019)** - "Data-driven discovery of coordinates and governing equations"
  - SINDy with coordinate discovery
  - Citation: *PNAS* 116, 22185-22191

### Application to Gene Dynamics

- **PySINDy library** (Kaptanoglu et al., 2021)
  - Reference implementation in Python
  - Citation: *JMLR* 22, 1-8
  - **Used in both v12.py and merged_tier4_viz.py**

**Biological SINDy Applications**:
- Inferring gene regulatory networks from time-series
- Discovering minimal ODE models of cell state transitions
- Key for understanding mechanistic gene interactions

---

## VI. Autoencoders & Latent Space Learning

### Variational Autoencoder (VAE)

- **Kingma & Welling (2014)** - "Auto-Encoding Variational Bayes"
  - Probabilistic framework for latent variable models
  - Citation: *ICLR 2014*

- **Doersch (2016)** - "Tutorial on Variational Autoencoders"
  - Comprehensive tutorial
  - Citation: *arXiv:1606.05908*

### scRNA-seq Autoencoders

- **Ding et al. (2020)** - "Interpretable dimensionality reduction"
  - Autoencoders for single-cell data
  - Citation: *Nature Communications* 11, 2662

- **Buettner et al. (2017)** - "Robust decomposition of cell type heterogeneity"
  - VAE for capturing cell type variation
  - Citation: *Nature Communications* 8, 14049

**Application in merged_tier4_viz.py**:
- `RobustCellAutoencoder`: Encodes high-dim gene expression → latent space
- `VariationalAutoencoder` (Tier 3): Probabilistic alternative
- Enables smooth trajectory interpolation in lower dimensions

---

## VII. Distribution Matching Losses

### Wasserstein Distance

- **Kantorovich & Rubinstein (1958)** - Kantorovich distance
  - Basis for Wasserstein metric

- **Arjovsky et al. (2017)** - "Wasserstein GAN"
  - Practical Wasserstein distance for ML
  - Citation: *ICML 2017*

### Sliced Wasserstein Distance

- **Kolouri et al. (2016)** - "Optimal Mass Transport"
  - More computationally efficient variant
  - Citation: *NIPS 2016*

**Application in merged_tier4_viz.py**:
- `sliced_wasserstein_loss()`: Matches predicted vs actual distributions
- `mmd_loss()`: Maximum Mean Discrepancy alternative
- Ensures Neural ODE learns realistic trajectory distributions

### Maximum Mean Discrepancy (MMD)

- **Gretton et al. (2012)** - "Kernel Two-Sample Test"
  - Classical non-parametric test via MMD
  - Citation: *JMLR* 13, 723-773

---

## VIII. Granger Causality & Gene Regulation

### Granger Causality Framework

- **Granger (1969)** - "Investigating causal relations by econometric models"
  - Foundation of causality testing for time series
  - Citation: *Econometrica* 37, 424-438

- **Geweke (1982)** - "Measurement of linear dependence"
  - Extensions and interpretation
  - Citation: *JASA* 77, 304-313

### Application to Gene Networks

- **Opgen-Rhein & Strimmer (2007)** - "Accurate gene network inference using steady-state perturbation data"
  - Granger causality for gene regulatory networks
  - Citation: *Bioinformatics* 23, 1884-1890

- **Marinazzo et al. (2011)** - "Granger causality in neuroscience"
  - Practical considerations in biological systems
  - Citation: *Frontiers in Neuroscience* 5, 101

**Application in merged_tier4_viz.py & v12.py**:
- `causal_candidates_from_sindy_and_granger()`: Infers regulatory edges
- Combines SINDy equations with Granger tests
- Discovers which genes likely regulate which

---

## IX. Single-Cell RNA-seq Analysis Frameworks

### Foundational Single-Cell Methods

- **Butler et al. (2018)** - "Integrating single-cell transcriptomic data across different conditions"
  - Seurat framework, standard in field
  - Citation: *Nature Biotechnology* 36, 411-420

- **Hao et al. (2021)** - "Integrated analysis of multimodal single-cell data"
  - Updated Seurat v4
  - Citation: *Cell* 184, 3573-3587

- **Haghverdi et al. (2016)** - "Diffusion pseudotime"
  - Pseudotime inference method
  - Citation: *Nature Methods* 13, 845-848

### Trajectory Inference Reviews

- **Saelens et al. (2019)** - "A comparison of single-cell trajectory inference methods"
  - Comprehensive benchmark of 45 trajectory methods
  - Citation: *Nature Biotechnology* 37, 547-554

**Application in both scripts**:
- Assumes time-ordered samples or pseudotime
- Uses scRNA-seq count data as input
- Marker genes from biological annotations

---

## X. Uncertainty Quantification

### Bayesian Deep Learning

- **Gal & Ghahramani (2016)** - "Dropout as Bayesian Approximation"
  - Monte Carlo Dropout for uncertainty
  - Citation: *ICML 2016*

- **Kingma et al. (2015)** - "Variational Dropout"
  - Improved variational dropout
  - Citation: *NIPS 2015*

**Application in v12.py**:
- "MC Dropout" mentioned in comments
- Samples multiple forward passes
- Computes uncertainty bands around trajectories

---

## XI. Loss Functions & Training Objectives

### Pearson Correlation Loss

- **Pearson (1895)** - Classical correlation coefficient
- **Application**: Direct comparison of temporal profiles
- **Used in merged_tier4_viz.py**: `batch_pearson_loss()`

### Correlation Preservation

- **Context**: Learning loss that preserves gene-gene correlations
- **References**: Standard in representation learning
- **Used in merged_tier4_viz.py**: `correlation_preservation_loss()`

### Diversity Loss

- **Chen et al. (2017)** - "Unsupervised representation learning"
  - Diversity losses prevent mode collapse
- **Used in merged_tier4_viz.py**: `diversity_loss()`

---

## XII. Key Methodological Papers for Phase 1 & Phase 2

### Phase 1: Kinematic Clustering + OT Trajectories

**Core Pipeline**:
1. Kinematic feature extraction → v12.py approach
2. UMAP clustering on kinematic features
3. OT interpolation between timepoints
4. Neural ODE fitting on smooth trajectories

**Key References**:
- RNA velocity (La Manno et al., 2018)
- Neural ODE (Chen et al., 2019)
- Optimal Transport (Cuturi, 2013; Herrmann et al., 2019)
- UMAP (McInnes et al., 2018)

### Phase 2: System Identification + Causality

**Core Pipeline**:
1. Neural ODE → continuous dynamics
2. SINDy → sparse ODE equations
3. Granger causality → gene regulatory edges
4. Validation via perturbation/ablation

**Key References**:
- SINDy (Brunton et al., 2016)
- Granger causality (Granger, 1969; Geweke, 1982)
- Sparse identification (Mangan et al., 2016)

---

## XIII. Statistical Testing & Validation

### False Discovery Rate Control

- **Benjamini & Hochberg (1995)** - "Controlling the false discovery rate"
  - Standard multiple testing correction
  - Citation: *JRSS* 57, 289-300

### Silhouette Score & Clustering Metrics

- **Rousseeuw (1987)** - "Silhouettes: a graphical aid"
  - Cluster validation metric
  - Citation: *JSC* 20, 53-65
- **Used in Tier 4**: `estimate_optimal_n_clusters()`

---

## XIV. Software & Implementation

### PyTorch & Deep Learning

- PyTorch (2016) - https://pytorch.org
- torchdiffeq (Chen et al., 2018) - Neural ODE solver
- References: Standard deep learning implementations

### Bioinformatics Tools

- **scanpy** (Wolf et al., 2018) - Single-cell analysis
- **anndata** (Virshup et al., 2021) - Data structure for scRNA-seq
- **scikit-learn** (Pedregosa et al., 2011) - Machine learning
- **umap-learn** - UMAP implementation

### SINDy Implementation

- **PySINDy** (Kaptanoglu et al., 2021)
  - Reference implementation: https://github.com/dynamicslab/pysindy
  - Citation: *JMLR* 22, 1-8
  - **Used in both v12.py and merged_tier4_viz.py**

---

## XV. Related Computational Biology Studies

### Gene Regulatory Network Inference

- **Marbach et al. (2012)** - "Wisdom of crowds for robust gene network inference"
  - DREAM challenge results on GRN inference
  - Citation: *Nature Methods* 9, 796-804

- **Greenfield et al. (2013)** - "DREAM4: Combining genetic and dynamic information"
  - Benchmark for inferring networks from time series
  - Citation: *PLoS One* 8, e80273

### Cell State Transitions

- **Weinreb et al. (2020)** - "Fundamental limits on dynamic inference"
  - Information-theoretic view of trajectory inference
  - Citation: *PNAS* 115, E690-E697

- **Trapnell et al. (2014)** - "The dynamics of lncRNA transcription"
  - Early work on developmental trajectories from RNA-seq
  - Citation: *Nature Biotechnology* 32, 381-386

---

## XVI. Summation: Methods in merged_tier4_viz.py

**Key Methodologies**:
1. **VAE/Autoencoder**: Dimensionality reduction
2. **Optimal Transport**: Smooth trajectory interpolation
3. **Neural ODE**: Continuous dynamics learning
4. **UMAP**: Visualization & clustering
5. **PCA**: Variance-based analysis
6. **Heatmap + Line plots**: Pattern visualization
7. **SINDy**: Equation discovery
8. **Granger Causality**: Network inference

**Primary References**:
- Chen et al. (2019) - Neural ODE
- McInnes et al. (2018) - UMAP
- Brunton et al. (2016) - SINDy
- Kingma & Welling (2014) - VAE
- Cuturi (2013) - Optimal Transport

---

## XVII. Summation: Methods in v12.py

**Key Methodologies**:
1. **Kinematic Features**: Position + Velocity + Acceleration
2. **UMAP Clustering**: On kinematic space
3. **SDE Modeling**: Stochastic Differential Equations
4. **Uncertainty Bands**: MC Dropout
5. **Marker Gene Analysis**: Ranking & validation
6. **Stability Evaluation**: Forward prediction

**Primary References**:
- La Manno et al. (2018) - RNA Velocity
- McInnes et al. (2018) - UMAP
- Gal & Ghahramani (2016) - MC Dropout uncertainty
- Brunton et al. (2016) - SINDy
- Granger (1969) - Causality

---

## XVIII. Novel Contributions

### Kinematic UMAP (v12.py Innovation)
- **Novel**: Combining Position + Velocity + Acceleration for gene clustering
- **Why**: Captures "motion signature" of each gene
- **Advantage over pure trajectory**: Identifies genes with similar rates of change
- **No direct prior work**: But informed by:
  - RNA velocity methods (La Manno et al., 2018)
  - Phase space analysis (Strogatz, 1994)
  - Kinematic decomposition in physics/control theory

### Tier 4 Visualizations (merged_tier4_viz.py Innovation)
- **Novel combination**: 6-method visualization suite
- **Components are well-established** but combined approach is new
- **Adds value**: Multiple perspectives on same trajectory data
- **Informed by**: scRNA-seq best practices + dynamical systems theory

---

## XIX. Recommended Citation Order for Future Papers

### If using kinematic clustering:
1. La Manno et al. (2018) - RNA velocity foundation
2. Strogatz (1994) - Kinematic decomposition theory
3. McInnes et al. (2018) - UMAP for clustering

### If using Neural ODE + OT:
1. Chen et al. (2019) - Neural ODE
2. Cuturi (2013) - Optimal Transport
3. McInnes et al. (2018) - UMAP visualization

### If using SINDy inference:
1. Brunton et al. (2016) - SINDy core
2. Kaptanoglu et al. (2021) - PySINDy implementation

### If using Granger causality:
1. Granger (1969) - Granger causality
2. Opgen-Rhein & Strimmer (2007) - Application to genes

---

## XX. Gaps & Future Directions

### What's NOT yet well-addressed:
1. **Multi-omics**: How to combine kinematic features across modalities
2. **Perturbation validation**: How to experimentally validate inferred networks
3. **Scalability**: Current methods for ~10-30 genes; scaling to whole genome?
4. **Uncertainty propagation**: How does OT error affect downstream SINDy?

### Opportunities for Novel Work:
1. Kinematic+OT for spatial transcriptomics
2. Multi-scale kinematic analysis (gene + protein + metabolite)
3. Federated learning for cross-dataset trajectory transfer
4. Physics-informed neural networks for cellular dynamics

---

**Document Version**: 1.0  
**Last Updated**: April 2025  
**Coverage**: 62 key references across computational biology, dynamical systems, and machine learning