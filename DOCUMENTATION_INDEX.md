# Documentation Index

**Last Updated**: 2026-05-06 | **Status**: Consolidated & Organized

## 📚 Active Documentation (Essential Reading)

### 🚀 START HERE

1. **[README.md](./README.md)** (Main Reference)
   - Project overview
   - Quick start (copy-paste ready)
   - Key achievements this session
   - Output file structure
   - Verification checklist

### 📖 How-To Guides

2. **[PIPELINE_EXECUTION_GUIDE.md](./PIPELINE_EXECUTION_GUIDE.md)** (Execution Reference)
   - Step-by-step execution instructions
   - Config file usage (YAML/JSON)
   - Expected output & runtime
   - Troubleshooting guide
   - Supercomputer integration (SLURM)
   - **Best for**: "How do I run this?"

3. **[docs/MLFLOW_GUIDE.md](./docs/MLFLOW_GUIDE.md)** (MLflow Dashboard Reference)
   - MLflow Web UI setup & launch instructions
   - UI screen structure (Experiments, Runs table, Run details)
   - Trajectory dynamics metrics interpretation (smoothness, local_continuity, emd)
   - Visualizing artifact figures (training loss curves, quality dashboard, bifurcated trajectories)
   - Multi-method comparative analysis (Compare Runs)
   - **Best for**: "How do I view and compare results in the browser UI?"

4. **[ARCHITECTURE.md](./ARCHITECTURE.md)** (Technical Reference)
   - Module breakdown
   - Data flow diagram
   - Configuration parameters
   - File naming conventions
   - Performance characteristics
   - **Best for**: "How does it work?" / "Where is X code?"

### ✅ Verification

4. **[VERIFICATION.md](./VERIFICATION.md)** (Status Report)
   - Error handling audit (0 silent failures)
   - Config compatibility (47/47 ✅)
   - Progress bar coverage (5 phases ✅)
   - Output file completeness (67+ files ✅)
   - **Best for**: "Is everything working?"

### 📚 Scientific Context

5. **[RESEARCH_FOUNDATION.md](./RESEARCH_FOUNDATION.md)**
   - Neural ODE theory
   - Optimal Transport principles
   - Single-cell biology context
   - **Best for**: Scientific background

6. **[KEY_PAPERS_REFERENCE.md](./KEY_PAPERS_REFERENCE.md)**
   - Core research papers
   - Implementation references
   - **Best for**: Literature citations

7. **[NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md](./NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md)**
   - Model comparison (Neural ODE-OT vs GAM)
   - Advantages/disadvantages
   - Use case guidance
   - **Best for**: "Why use this method?"

8. **[LITERATURE_REVIEW.md](./LITERATURE_REVIEW.md)**
   - Related work survey
   - Method evolution
   - **Best for**: Contextualizing contributions

---

## 📦 Obsolete Documentation

Files moved to `obsolete/` folder (29 files total):
- Phase 1/2/3 guides (superseded)
- Tier 1-4 implementation notes (deprecated)
- Legacy execution guides (tier-based, no longer used)
- Baseline comparison notes
- Previous refactoring reports

**Access**: See `obsolete/` folder for historical context if needed

---

## 🎯 Quick Navigation

### By Task

| Task | Document | Section |
|------|----------|---------|
| "Run the pipeline" | PIPELINE_EXECUTION_GUIDE.md | Basic Execution |
| "Understand the code" | ARCHITECTURE.md | Module Breakdown |
| "Check if working" | VERIFICATION.md | Verification Checklist |
| "Learn the theory" | RESEARCH_FOUNDATION.md | All |
| "See example configs" | PIPELINE_EXECUTION_GUIDE.md | Configuration Files |
| "Debug an error" | PIPELINE_EXECUTION_GUIDE.md | Troubleshooting |
| "Run on supercomputer" | PIPELINE_EXECUTION_GUIDE.md | Supercomputer Execution |
| "Understand output" | ARCHITECTURE.md | Output Organization |

### By Audience

**New Users**:
1. README.md (overview)
2. PIPELINE_EXECUTION_GUIDE.md (get running)
3. VERIFICATION.md (confirm working)

**Developers**:
1. ARCHITECTURE.md (code structure)
2. PIPELINE_EXECUTION_GUIDE.md (config parameters)
3. RESEARCH_FOUNDATION.md (algorithm details)

**Researchers**:
1. RESEARCH_FOUNDATION.md (theory)
2. KEY_PAPERS_REFERENCE.md (citations)
3. NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md (methods)

---

## 📊 Documentation Stats

| Category | Count |
|----------|-------|
| **Active Documents** | 8 |
| **Obsolete Documents** | 29 |
| **Total** | 37 |

**Active Breakdown**:
- Execution guides: 1
- Architecture/design: 1
- Verification: 1
- Scientific context: 5

---

## 🔄 When to Update

Update these documents when:

| Document | When to Update |
|----------|---|
| README.md | Major features added, new quick start needed |
| PIPELINE_EXECUTION_GUIDE.md | New config format, new execution mode, changed CLI interface |
| ARCHITECTURE.md | New modules added, significant refactoring, new file output |
| VERIFICATION.md | After major code changes, new testing round, status changes |
| Others | As new research findings emerge |

---

## 📝 Sessions & Checkpoints

See session folder for detailed turn-by-turn history:
- **Session checkpoints**: `/Users/tony/.copilot/session-state/.../checkpoints/`
- **Plan tracking**: `/Users/tony/.copilot/session-state/.../plan.md`

Latest checkpoint: `003-added-tqdm-and-verified-config.md`

---

## ✨ What Changed This Session

**Documentation Reorganization**:
- ✅ Consolidated 37 documents to 8 active + 29 obsolete
- ✅ Created unified README.md (single entry point)
- ✅ Created PIPELINE_EXECUTION_GUIDE.md (practical reference)
- ✅ Created ARCHITECTURE.md (technical reference)
- ✅ Created VERIFICATION.md (status report)
- ✅ Organized obsolete documents in `obsolete/` folder

**Code Changes** (Previous session):
- ✅ 16 new visualization functions
- ✅ tqdm progress bars on 5 long-running phases
- ✅ 67+ output files (Modules parity achieved)
- ✅ Complete error handling audit (no silent failures)
- ✅ All 47 configs verified working

---

## 💡 Tips

1. **Bookmark README.md** - Start here for any question
2. **Check VERIFICATION.md** - To confirm everything is working
3. **Use ARCHITECTURE.md** - To navigate the codebase
4. **Reference PIPELINE_EXECUTION_GUIDE.md** - For command-line usage
5. **Consult obsolete/** - For historical context on design decisions

---

## 🚀 Ready to Start?

```bash
cd /Users/tony/workspace/neural_ode_ot

# Run the pipeline
python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml

# Check progress
watch -n 5 "ls -la exp_030*/plots/ | tail -5"
```

See **[PIPELINE_EXECUTION_GUIDE.md](./PIPELINE_EXECUTION_GUIDE.md)** for detailed instructions.
