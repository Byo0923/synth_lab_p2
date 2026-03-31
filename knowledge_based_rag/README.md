# v5 Knowledge-Based RAG Data Upgrading System

Upgrades existing educational datasets to doctoral level using knowledge-based RAG

## Overview

This system (v5) takes existing datasets with questions, thinking processes, and answers, and upgrades them to doctoral-level educational materials using knowledge-based RAG technology.

### Key Features of v5
- 🎓 **Doctoral-Level Upgrade**: Transforms existing problems into doctoral-level challenges with theoretical depth and mathematical rigor
- 🧠 **Enhanced Thinking Process**: Expands basic reasoning into comprehensive theoretical analysis
- 📚 **Knowledge-Based RAG**: Utilizes specialized knowledge from ArXiv papers for theoretical grounding
- ✅ **Answer Validation**: Verifies and enhances existing answers with doctoral-level precision
- 🤖 **Qwen3-235B-A22B**: Powered by state-of-the-art language model for academic processing
- ⚡ **vLLM Optimization**: 8-GPU parallel processing for efficient upgrading
- 🔄 **Three-Stage Processing**: Systematic upgrade → enhancement → validation workflow

### Difference from v4
- **v4**: Creates new problems from scratch
- **v5**: Upgrades existing data to doctoral level

## Setup

### 1. Environment Setup

```bash
# Setup shared environment
cd /home/Competition2025/P05/P05U001/team_suzuki/data/data_generation/sft_data_generation
./setup_shared_environment.sh
```

### 2. Configuration

Copy and edit the configuration file:

```bash
cd v5_knowledge_based_rag
cp config/.env.example config/.env
# Edit HF_TOKEN with your Hugging Face token
vim config/.env
```

Important configuration items:
- `HF_TOKEN`: Hugging Face access token (required)
- `MODEL_PATH`: /home/Competition2025/P05/shareP05/models/Qwen3-235B-A22B-Thinking-2507
- `KNOWLEDGE_INDEX_PATH`: /home/Competition2025/P05/shareP05/data_generation/knowledge_indexes/knowledge_index.faiss
- `SEED_DATASET`: Default dataset to upgrade (can be overridden via command line)

### 3. Knowledge Index Preparation

Use existing knowledge index (built by v4):

```bash
# Verify knowledge index exists
ls -la /home/Competition2025/P05/shareP05/data_generation/knowledge_indexes/
```

## Usage

### Basic Execution (Upgrade Existing Data)

```bash
# Upgrade existing dataset (single node)
sbatch scripts/run_generate_data.sh --dataset team-suzuki/YOUR_EXISTING_DATASET

# Example: Upgrade dataset with questions, thinking, and answers
sbatch scripts/run_generate_data.sh --dataset team-suzuki/SFT_006_origin_1 --limit 100
```

### Dataset Configuration

Default seed dataset can be specified via environment variable or command line:

**Environment Variable:**
```bash
# In config/.env file
SEED_DATASET=team-suzuki/SFT_006_origin_1
```

**Command Line Argument:**
```bash
sbatch scripts/run_generate_data.sh --dataset team-suzuki/YOUR_DATASET
```

### Input Data Requirements

v5 requires an existing dataset with the following fields:

```json
{
  "question": "Existing question text",
  "think": "Existing thinking process",
  "answer": "Existing answer",
  "subject": "Subject name (optional)",
  "question_type": "Problem type (optional)",
  "data_id": "Data ID (optional)"
}
```

### ArXiv Scraping (Optional)

To collect new research papers:

```bash
# Collect ArXiv papers from 24 categories
./scripts/run_scraping.sh

# Custom parameters
./scripts/run_scraping.sh 100  # 100 papers per batch
```

Default categories:
- **CS**: AI, LG, CL, CV, CC, LO, DS, IT
- **Math**: CO, PR, NT, LO, OC, DS, GR
- **Stat**: ML, TH, CO, ME, AP
- **Physics**: comp-ph
- **EESS**: SY, SP

## Processing Flow

1. **Problem Upgrade**: Transforms existing problems to doctoral level using knowledge RAG
2. **Thinking Enhancement**: Expands basic reasoning into comprehensive theoretical analysis
3. **Answer Validation**: Verifies and enhances existing answers with improved precision

## Directory Structure

```
v5_knowledge_based_rag/
├── config/
│   ├── .env                     # Environment configuration
│   └── .env.example             # Configuration template
├── scripts/
│   ├── run_generate_data.sh     # Data upgrade script
│   ├── run_build_index.sh       # Index building (shared with v4)
│   └── monitor_and_merge.py     # Output monitoring and merging
├── data_generation/
│   ├── generate_data.py         # Main upgrade logic
│   ├── dynamic_task_queue.py    # Dynamic task queue for distributed processing
│   └── prompts/
│       └── prompt_templates.py   # Prompt templates (v5 enhanced)
├── rag/
│   └── knowledge_rag_store.py   # RAG store implementation
└── arxiv/
    ├── arxiv_scraper.py          # ArXiv scraper with license checking
    └── build_knowledge_from_hf.py # HF index builder
```

## Output

Upgraded data is saved to:
```
/home/Competition2025/P05/shareP05/data_generation/
├── data_generation_output/
│   ├── v5_doctoral_upgrade/     # Upgraded doctoral-level problems
│   └── logs/                    # Execution logs
├── data_generation/knowledge_indexes/        # BGE knowledge indexes
└── task_queue/                   # Task queue state
```

### Output Data Format

Upgraded data includes:

```json
{
  "question": "Doctoral-level upgraded problem",
  "think": "Enhanced theoretical thinking process",
  "answer": "Validated and enhanced answer",
  "data_id": "original_id_v5_upgraded_timestamp",
  "subject": "Subject",
  "question_type": "Problem type",
  "upgrade_source": "v5_doctoral_enhancement",
  "used_knowledge_rag": true,
  "knowledge_docs_count": 5,
  "validation_notes": "Validation process notes",
  "original_data": {
    "question": "Original question",
    "think": "Original thinking process", 
    "answer": "Original answer"
  }
}
```

## Dynamic Task Queue Features

- **Fault Tolerance**: Automatic task reassignment when nodes fail
- **Dynamic Scaling**: Add/remove nodes during execution
- **Duplicate Prevention**: File locks ensure reliable task management
- **Progress Tracking**: Checkpoint functionality for resuming from interruptions
- **Heartbeat**: Worker status updates every 30 seconds
- **Task Timeout**: Automatic reassignment after 10 minutes

## Parameter Settings

### Model Configuration (config/.env)
```bash
MODEL_PATH=/home/Competition2025/P05/shareP05/models/Qwen3-235B-A22B-Thinking-2507
TENSOR_PARALLEL_SIZE=8
GPU_MEMORY_UTILIZATION=0.95
MAX_MODEL_LEN=16384
```

### RAG Settings
```bash
USE_KNOWLEDGE_RAG=true
KNOWLEDGE_TOP_K=5
KNOWLEDGE_SIMILARITY_THRESHOLD=0.4
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
```

### Generation Settings
```bash
NUM_COT_CANDIDATES=3
COT_TEMPERATURE=0.4
DEFAULT_DIFFICULTY=doctoral
```

## Troubleshooting

### Knowledge Index Not Found

```bash
# Verify index exists
ls -la /home/Competition2025/P05/shareP05/data_generation/knowledge_indexes/

# Rebuild index if needed
./scripts/run_build_index.sh
```

### Hugging Face Access Error

```bash
# Check token
grep HF_TOKEN config/.env

# Update token
vim config/.env  # Update HF_TOKEN
```

### Memory Issues

Adjust in config/.env:
- `GPU_MEMORY_UTILIZATION`: 0.95 → 0.90
- `MAX_MODEL_LEN`: 16384 → 8192
- `MAX_NUM_SEQS`: 1024 → 512

### vLLM Errors

```bash
# Verify Ray is disabled
export VLLM_USE_RAY=0
export VLLM_DISTRIBUTED_EXECUTOR_BACKEND=mp

# Retry execution
sbatch scripts/run_generate_data.sh
```

## Performance Optimization

### Recommended Settings (Qwen3-235B-A22B-Thinking-2507)
- **GPU**: 8 x H100 (80GB)
- **Tensor Parallel**: 8
- **Batch Size**: 1024 sequences
- **Memory Utilization**: 95%
- **Block Size**: 8

### Tunable Parameters
- `NUM_COT_CANDIDATES`: Number of CoT candidates (default: 3)
- `KNOWLEDGE_TOP_K`: Number of knowledge documents to retrieve (default: 5)
- `KNOWLEDGE_SIMILARITY_THRESHOLD`: Similarity threshold (default: 0.4)
- `BATCH_INTERVAL`: ArXiv scraping batch interval (default: 300 seconds)

## Dependencies

Main Python packages:
- `vllm==0.6.3.post1`
- `transformers==4.46.3`
- `faiss-gpu==1.8.0`
- `sentence-transformers`
- `datasets==3.0.1`
- `beautifulsoup4==4.12.3`
- `PyPDF2==3.0.1`

See `environment.yaml` for complete list.

## Implementation Details

### Text Sanitization
The system includes comprehensive text sanitization to ensure high-quality output:
- Removes `<think>` tags and meta-commentary
- Cleans up formatting and consecutive empty lines
- Ensures publication-ready text quality

### Knowledge RAG Integration
- Uses BGE embeddings for efficient knowledge retrieval
- Searches ArXiv papers and academic content
- Integrates relevant knowledge into problem upgrading
- Maintains context relevance through similarity thresholds

### Three-Stage Processing Pipeline
1. **Problem Upgrade Stage**: Enhances complexity and theoretical depth
2. **Thinking Enhancement Stage**: Expands reasoning with theoretical frameworks
3. **Answer Validation Stage**: Ensures comprehensive and accurate solutions

## License

MIT License

## Support

For issues or questions, please create an issue on GitHub.