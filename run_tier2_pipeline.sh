#!/bin/bash

################################################################################
# Tier 2 Analysis Pipeline - Master Execution Script
#
# Purpose: Orchestrate the complete Tier 2 analysis workflow
# Modules:
#   1. PubMed Literature Validator
#   2. GO Term Enrichment Analyzer
#   3. PPI Network Analyzer
#   4. Tier 2 Integration (unified ranking)
#
# Usage:
#   bash run_tier2_pipeline.sh [options]
#
# Options:
#   --candidates PATH       Path to novel_candidates_ranked.csv
#   --output-dir PATH       Output directory (default: experiments/analysis/)
#   --top-n N              Number of candidates to analyze (default: 100)
#   --make-plots            Generate visualizations
#   --force-refresh-pubmed  Refresh PubMed cache
#   --verbose               Enable verbose logging
#   --help                  Show this help message
#
# Author: Neural ODE-OT Tier 2 Team
################################################################################

set -e  # Exit on any error

# Default configuration
CANDIDATES_CSV="experiments/analysis/novel_candidates/novel_candidates_ranked.csv"
OUTPUT_DIR="experiments/analysis"
TOP_N=100
MAKE_PLOTS=false
FORCE_REFRESH_PUBMED=false
VERBOSE=false
PUBMED_CACHE="pubmed_cache.json"
TOOLS_DIR="experiments/tools"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[✓]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

log_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# Print header
print_header() {
    echo ""
    echo "================================================================================"
    echo "  Tier 2 Comprehensive Biology Analysis Pipeline"
    echo "  Neural ODE-OT Candidate Validation & Integration"
    echo "================================================================================"
    echo ""
}

# Print section header
print_section() {
    echo ""
    echo "================================================================================",
    echo "  $1"
    echo "================================================================================"
    echo ""
}

# Parse command line arguments
parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --candidates)
                CANDIDATES_CSV="$2"
                shift 2
                ;;
            --output-dir)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            --top-n)
                TOP_N="$2"
                shift 2
                ;;
            --make-plots)
                MAKE_PLOTS=true
                shift
                ;;
            --force-refresh-pubmed)
                FORCE_REFRESH_PUBMED=true
                shift
                ;;
            --verbose)
                VERBOSE=true
                shift
                ;;
            --help)
                show_help
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
}

# Show help message
show_help() {
    echo "Usage: bash run_tier2_pipeline.sh [options]"
    echo ""
    echo "Options:"
    echo "  --candidates PATH           Path to novel_candidates_ranked.csv"
    echo "  --output-dir PATH           Output directory (default: experiments/analysis/)"
    echo "  --top-n N                   Number of candidates to analyze (default: 100)"
    echo "  --make-plots                Generate visualizations"
    echo "  --force-refresh-pubmed      Refresh PubMed cache (re-query all)"
    echo "  --verbose                   Enable verbose logging"
    echo "  --help                      Show this help message"
}

# Check prerequisites
check_prerequisites() {
    print_section "Checking Prerequisites"

    # Check if candidates file exists
    if [[ ! -f "$CANDIDATES_CSV" ]]; then
        log_error "Candidates file not found: $CANDIDATES_CSV"
        exit 1
    fi
    log_success "Found candidates file: $CANDIDATES_CSV"

    # Check if tools directory exists
    if [[ ! -d "$TOOLS_DIR" ]]; then
        log_error "Tools directory not found: $TOOLS_DIR"
        exit 1
    fi
    log_success "Found tools directory: $TOOLS_DIR"

    # Check required Python packages
    log_info "Checking Python dependencies..."
    pixi run python -c "import pandas, requests, networkx, gseapy, biopython" 2>/dev/null || {
        log_warning "Missing Python packages. Install with:"
        log_warning "  pip install pandas requests networkx gseapy biopython"
    }

    # Check NCBI email configuration
    if [[ -z "$NCBI_EMAIL" ]]; then
        log_warning "NCBI_EMAIL not set. Using default."
        export NCBI_EMAIL="researcher@institution.edu"
    fi
    log_success "NCBI configured: $NCBI_EMAIL"

    echo ""
}

# Create output directories
setup_directories() {
    print_section "Setting Up Output Directories"

    mkdir -p "$OUTPUT_DIR"/pubmed_results
    mkdir -p "$OUTPUT_DIR"/go_enrichment
    mkdir -p "$OUTPUT_DIR"/ppi_networks
    mkdir -p "$OUTPUT_DIR"/tier2_integrated_report

    log_success "Created output directories"
    echo ""
}

# Run PubMed module
run_pubmed_module() {
    print_section "Module 1: PubMed Literature Validation"

    local pubmed_args=(
        "--candidates" "$CANDIDATES_CSV"
        "--top-n" "$TOP_N"
        "--output-dir" "$OUTPUT_DIR/pubmed_results"
        "--cache" "$PUBMED_CACHE"
    )

    if [[ "$FORCE_REFRESH_PUBMED" == true ]]; then
        pubmed_args+=("--force-refresh")
    fi

    if [[ "$VERBOSE" == true ]]; then
        pubmed_args+=("--verbose")
    fi

    log_info "Running PubMed search for top $TOP_N candidates..."
    log_info "Command: python $TOOLS_DIR/pubmed_literature_validator.py ${pubmed_args[@]}"

    if pixi run python "$TOOLS_DIR/pubmed_literature_validator.py" "${pubmed_args[@]}"; then
        log_success "PubMed module completed"
        PUBMED_RESULTS="$OUTPUT_DIR/pubmed_results/pubmed_search_results.csv"
        if [[ -f "$PUBMED_RESULTS" ]]; then
            log_success "Results saved to: $PUBMED_RESULTS"
        fi
    else
        log_error "PubMed module failed"
        return 1
    fi

    echo ""
}

# Run GO enrichment module
run_go_module() {
    print_section "Module 2: Gene Ontology Enrichment Analysis"

    local go_args=(
        "--candidates" "$CANDIDATES_CSV"
        "--top-n" "$TOP_N"
        "--output-dir" "$OUTPUT_DIR/go_enrichment"
    )

    if [[ "$MAKE_PLOTS" == true ]]; then
        go_args+=("--make-plots")
    fi

    if [[ "$VERBOSE" == true ]]; then
        go_args+=("--verbose")
    fi

    log_info "Running GO term enrichment for top $TOP_N candidates..."
    log_info "Command: python $TOOLS_DIR/go_enrichment_analyzer.py ${go_args[@]}"

    if pixi run python "$TOOLS_DIR/go_enrichment_analyzer.py" "${go_args[@]}"; then
        log_success "GO enrichment module completed"
        GO_RESULTS="$OUTPUT_DIR/go_enrichment/enrichment_analysis.json"
        if [[ -f "$GO_RESULTS" ]]; then
            log_success "Results saved to: $GO_RESULTS"
        fi
    else
        log_error "GO enrichment module failed"
        return 1
    fi

    echo ""
}

# Run PPI network module
run_ppi_module() {
    print_section "Module 3: Protein-Protein Interaction Network Analysis"

    local ppi_args=(
        "--candidates" "$CANDIDATES_CSV"
        "--top-n" "$TOP_N"
        "--output-dir" "$OUTPUT_DIR/ppi_networks"
    )

    if [[ "$MAKE_PLOTS" == true ]]; then
        ppi_args+=("--make-plots")
    fi

    if [[ "$VERBOSE" == true ]]; then
        ppi_args+=("--verbose")
    fi

    log_info "Running PPI network analysis for top $TOP_N candidates..."
    log_info "Command: python $TOOLS_DIR/ppi_network_analyzer.py ${ppi_args[@]}"

    if pixi run python "$TOOLS_DIR/ppi_network_analyzer.py" "${ppi_args[@]}"; then
        log_success "PPI network module completed"
        PPI_RESULTS="$OUTPUT_DIR/ppi_networks/network_centrality_ranking.csv"
        if [[ -f "$PPI_RESULTS" ]]; then
            log_success "Results saved to: $PPI_RESULTS"
        fi
    else
        log_error "PPI network module failed"
        return 1
    fi

    echo ""
}

# Run integration module
run_integration_module() {
    print_section "Module 4: Tier 2 Integration & Unified Ranking"

    # Verify input files from previous modules
    if [[ ! -f "$PUBMED_RESULTS" ]]; then
        log_error "PubMed results not found: $PUBMED_RESULTS"
        return 1
    fi

    if [[ ! -f "$GO_RESULTS" ]]; then
        log_error "GO enrichment results not found: $GO_RESULTS"
        return 1
    fi

    if [[ ! -f "$PPI_RESULTS" ]]; then
        log_error "PPI results not found: $PPI_RESULTS"
        return 1
    fi

    local integration_args=(
        "--candidates" "$CANDIDATES_CSV"
        "--pubmed" "$PUBMED_RESULTS"
        "--enrichment" "$GO_RESULTS"
        "--ppi" "$PPI_RESULTS"
        "--output-dir" "$OUTPUT_DIR/tier2_integrated_report"
    )

    if [[ "$VERBOSE" == true ]]; then
        integration_args+=("--verbose")
    fi

    log_info "Integrating results from all modules..."
    log_info "Command: python $TOOLS_DIR/tier2_integration.py ${integration_args[@]}"

    if pixi run python "$TOOLS_DIR/tier2_integration.py" "${integration_args[@]}"; then
        log_success "Integration module completed"
        FINAL_REPORT="$OUTPUT_DIR/tier2_integrated_report/comprehensive_report.md"
        if [[ -f "$FINAL_REPORT" ]]; then
            log_success "Final report saved to: $FINAL_REPORT"
        fi
    else
        log_error "Integration module failed"
        return 1
    fi

    echo ""
}

# Print final summary
print_summary() {
    print_section "Tier 2 Pipeline Complete - Summary"

    echo "Generated Reports:"
    echo ""

    if [[ -f "$OUTPUT_DIR/pubmed_results/pubmed_search_results.csv" ]]; then
        echo "  1. PubMed Literature Evidence"
        echo "     → $OUTPUT_DIR/pubmed_results/"
        echo ""
    fi

    if [[ -f "$OUTPUT_DIR/go_enrichment/enrichment_analysis.json" ]]; then
        echo "  2. Gene Ontology Enrichment"
        echo "     → $OUTPUT_DIR/go_enrichment/"
        echo ""
    fi

    if [[ -f "$OUTPUT_DIR/ppi_networks/network_centrality_ranking.csv" ]]; then
        echo "  3. PPI Network Analysis"
        echo "     → $OUTPUT_DIR/ppi_networks/"
        echo ""
    fi

    if [[ -f "$OUTPUT_DIR/tier2_integrated_report/comprehensive_report.md" ]]; then
        echo "  4. Integrated Ranking & Report"
        echo "     → $OUTPUT_DIR/tier2_integrated_report/comprehensive_report.md"
        echo ""
    fi

    echo "Next Steps:"
    echo "  1. Review comprehensive report: $OUTPUT_DIR/tier2_integrated_report/comprehensive_report.md"
    echo "  2. Examine integrated ranking: $OUTPUT_DIR/tier2_integrated_report/integrated_ranking.csv"
    echo "  3. Design wet-lab validation experiments for top candidates"
    echo "  4. Cross-validate with independent datasets"
    echo ""

    echo "================================================================================"
    log_success "Tier 2 Pipeline Completed Successfully!"
    echo "================================================================================"
    echo ""
}

# Main execution
main() {
    print_header

    parse_arguments "$@"

    log_info "Configuration:"
    log_info "  Candidates: $CANDIDATES_CSV"
    log_info "  Output Dir: $OUTPUT_DIR"
    log_info "  Top N: $TOP_N"
    log_info "  Make Plots: $MAKE_PLOTS"
    log_info "  Verbose: $VERBOSE"
    echo ""

    # Execute pipeline
    check_prerequisites
    setup_directories

    if ! run_pubmed_module; then
        log_error "Pipeline failed at PubMed module"
        exit 1
    fi

    if ! run_go_module; then
        log_error "Pipeline failed at GO enrichment module"
        exit 1
    fi

    if ! run_ppi_module; then
        log_error "Pipeline failed at PPI network module"
        exit 1
    fi

    if ! run_integration_module; then
        log_error "Pipeline failed at integration module"
        exit 1
    fi

    print_summary
}

# Run main function
main "$@"
