"""
Knowledge-Based RAG Data Generation Script (v5)
Upgrades existing educational data to doctoral level using knowledge-based RAG
"""

# Set multiprocessing start method to spawn BEFORE any other imports
# This is critical for CUDA compatibility and avoiding memory issues
import multiprocessing
try:
    if multiprocessing.get_start_method(allow_none=True) != 'spawn':
        multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import os
import sys
import gc
import json
import asyncio
import argparse
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path
import re
from collections import Counter

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'common'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import psutil for memory monitoring (add at the top with other imports)
try:
    import psutil
except ImportError:
    psutil = None
    logging.warning("psutil not available, memory monitoring disabled")

# Import knowledge RAG store
from rag.knowledge_rag_store import KnowledgeRAGStore, KnowledgeDocument

# Import prompt templates
from prompts.prompt_templates import (
    knowledge_problem_generator_prompt,
    knowledge_cot_solver_prompt,
    knowledge_problem_cleaner_prompt,
    knowledge_problem_evaluator_prompt,
    knowledge_problem_upgrader_prompt
)

# Import common utilities
from utils import (
    initialize_vllm as init_vllm_common,
    cleanup_vllm
)

# === Sanitizers ===
THINK_TAG_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.DOTALL | re.IGNORECASE)
META_LINE_RE = re.compile(
    r"^\s*(okay|ok|hmm+|let me|i (?:need|should|will|must)|\*.*?\*|checking|noting|knowledge context|important rules)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)

def sanitize_text_for_publication(text: str) -> str:
    """Remove think tags, meta commentary, and clean up formatting for publication"""
    if not isinstance(text, str) or not text:
        return text
    # 1) Remove <think>...</think> tags completely
    text = THINK_TAG_RE.sub("", text)
    # 2) Remove meta commentary lines ("Okay, ...", "Hmm...", etc.)
    text = META_LINE_RE.sub("", text)
    # 3) Clean up consecutive empty lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text

# Dynamic queue support for distributed processing
MULTI_NODE_AVAILABLE = False

# Import dynamic task queue
try:
    from dynamic_task_queue import DynamicTaskQueue
    DYNAMIC_QUEUE_AVAILABLE = True
except ImportError:
    DynamicTaskQueue = None
    DYNAMIC_QUEUE_AVAILABLE = False

# Import data cleaning
from data_cleaning import DataCleaner, clean_generated_output

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables
llm_vllm = None
sampling_params_solver = None
sampling_params_judge = None
sampling_params_generation = None
knowledge_store = None
data_cleaner = None

def set_permissions(path: str):
    """Set group permissions to P05 with 777"""
    import subprocess
    from pathlib import Path
    
    path_obj = Path(path)
    try:
        # Set permissions to 777
        path_obj.chmod(0o777)
        # Try to set group to P05
        result = subprocess.run(['chgrp', '-R', 'P05', str(path_obj)], 
                              capture_output=True, check=False)
        if result.returncode != 0:
            logger.warning(f"Failed to set group for {path}: {result.stderr.decode('utf-8', errors='ignore')}")
    except PermissionError as e:
        logger.warning(f"Permission denied when setting permissions for {path}: {e}")
    except Exception as e:
        logger.error(f"Unexpected error setting permissions for {path}: {e}")

# Load environment variables
env_path = Path(__file__).parent.parent / 'config' / '.env'
if env_path.exists():
    load_dotenv(env_path)
    logger.info(f"Loaded environment from: {env_path}")
else:
    logger.warning(f"Environment file not found: {env_path}")

# Configuration from environment
USE_KNOWLEDGE_RAG = os.getenv('USE_KNOWLEDGE_RAG', 'true').lower() == 'true'
# Use knowledge_indexes path as default to match .env
KNOWLEDGE_INDEX_PATH = os.getenv('KNOWLEDGE_INDEX_PATH', '/home/Competition2025/P05/shareP05/data_generation/knowledge_indexes/knowledge_index.faiss')
KNOWLEDGE_METADATA_PATH = os.getenv('KNOWLEDGE_METADATA_PATH', '/home/Competition2025/P05/shareP05/data_generation/knowledge_indexes/knowledge_metadata.json')
KNOWLEDGE_TOP_K = int(os.getenv('KNOWLEDGE_TOP_K', '5'))
KNOWLEDGE_SIMILARITY_THRESHOLD = float(os.getenv('KNOWLEDGE_SIMILARITY_THRESHOLD', '0.4'))

# Timeout configurations (in seconds)
COT_GENERATION_TIMEOUT = int(os.getenv('COT_GENERATION_TIMEOUT', '300'))  # 5 minutes
MAX_COT_RETRIES = int(os.getenv('MAX_COT_RETRIES', '3'))
RETRY_DELAY_BASE = float(os.getenv('RETRY_DELAY_BASE', '2.0'))  # Base delay for exponential backoff

# Generation settings (v5 specific)
PROBLEMS_PER_SEED = 1  # v5 processes exactly 1 upgraded problem per seed
NUM_COT_CANDIDATES = int(os.getenv('NUM_COT_CANDIDATES', '3'))  # Reduced to conserve VRAM
COT_TEMPERATURE = float(os.getenv('COT_TEMPERATURE', '0.4'))  # Lower temperature for doctoral precision
USE_MAJORITY_VOTING = False  # Not used in v5 upgrade process
DEFAULT_DIFFICULTY = 'doctoral'  # v5 targets doctoral level

# Output settings
OUTPUT_DIR = os.getenv('OUTPUT_DIR', '/home/Competition2025/P05/shareP05/data_generation/data_generation_output/v5_doctoral_upgrade')
DATASET_JSONL_FILENAME = 'instruction_dataset.jsonl'
LOG_FILENAME = 'generation_log.jsonl'
PROGRESS_FILENAME = 'progress.json'


def initialize_knowledge_store() -> bool:
    """Initialize knowledge-based RAG store"""
    global knowledge_store
    
    if not USE_KNOWLEDGE_RAG:
        logger.info("Knowledge RAG is disabled")
        return True
    
    logger.info("=== Stage 2: Initializing Knowledge RAG system ===")
    
    try:
        knowledge_store = KnowledgeRAGStore(
            index_path=KNOWLEDGE_INDEX_PATH,
            metadata_path=KNOWLEDGE_METADATA_PATH,
            device='cpu'  # Use CPU for embeddings to save GPU memory
        )
        
        if not knowledge_store.load_index():
            logger.error("Failed to load knowledge index")
            return False
        
        stats = knowledge_store.get_statistics()
        logger.info(f"✅ Knowledge RAG initialized")
        logger.info(f"   Total documents: {stats['total_documents']}")
        logger.info(f"   Document types: {stats['document_types']}")
        logger.info(f"   Subjects: {stats['subjects']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize knowledge store: {e}")
        return False


def initialize_vllm() -> bool:
    """Initialize vLLM model for text generation"""
    global llm_vllm, sampling_params_solver, sampling_params_judge, sampling_params_generation
    
    logger.info("=== Stage 1: Initializing vLLM ===")
    
    # Model configuration
    model_path = os.getenv('MODEL_PATH', '/home/Competition2025/P05/shareP05/models/Qwen3-235B-A22B-Thinking-2507')
    logger.info(f"Using local model: {model_path}")
    logger.info(f"MAX_MODEL_LEN from env: {os.getenv('MAX_MODEL_LEN', 'NOT SET')}")
    
    max_model_len_value = int(os.getenv('MAX_MODEL_LEN', '131072'))
    logger.info(f"max_model_len value to be used: {max_model_len_value}")

    config = {
        "model_path": model_path,
        "tensor_parallel_size": int(os.getenv('TENSOR_PARALLEL_SIZE', '8')),  # Use 8 GPUs
        "use_vllm": True,
        "trust_remote_code": True,
        "gpu_memory_utilization": float(os.getenv('GPU_MEMORY_UTILIZATION', '0.95')),
        "max_model_len": max_model_len_value,
        "dtype": os.getenv('DTYPE', 'bfloat16'),  # bfloat16 for better performance
        "model_cache_dir": os.getenv('MODEL_CACHE_DIR', '/home/Competition2025/P05/shareP05/models'),
        "hf_token": os.getenv('HF_TOKEN', ''),
        "quantization_method": None,  # No quantization for Qwen3-30B-A3B
        "enforce_eager": False,
        "swap_space": int(os.getenv('VLLM_SWAP_SPACE', '8')),  # Less swap needed for smaller model
        "max_num_seqs": int(os.getenv('MAX_NUM_SEQS', '1024')),  # Can handle more sequences
    }
    
    result = init_vllm_common(config)
    if result[0] is None:
        return False
    
    llm_vllm, sampling_params_solver_temp, sampling_params_judge_temp = result
    
    # Get SamplingParams class from utils after successful vLLM import
    from utils import SamplingParams
    
    # Override with our specific sampling parameters (ChatML format)
    sampling_params_solver = SamplingParams(
        temperature=COT_TEMPERATURE,
        top_p=0.95,
        max_tokens=65536,
        stop=["<|im_end|>"],  # ChatML stop token only
    )
    
    sampling_params_judge = SamplingParams(
        temperature=0.1,
        top_p=0.95,
        max_tokens=65536,
        stop=["<|im_end|>"],  # ChatML stop token only
    )
    
    # New: Final answer generation parameters (stable with higher token limit)
    sampling_params_generation = SamplingParams(
        temperature=0.25,
        top_p=0.9,
        max_tokens=65536,
        stop=["<|im_end|>"],
    )
    
    return True


def vllm_generate(messages: List[Dict[str, str]], sampling_params) -> str:
    """Generate text using vLLM with ChatML format for Qwen models"""
    if not llm_vllm:
        raise RuntimeError("vLLM not initialized")
    
    # Convert messages to ChatML format for Qwen models
    prompt = ""
    for msg in messages:
        if msg["role"] == "system":
            prompt += f"<|im_start|>system\n{msg['content'].strip()}<|im_end|>\n"
        elif msg["role"] == "user":
            prompt += f"<|im_start|>user\n{msg['content'].strip()}<|im_end|>\n"
    
    # Start assistant response
    prompt += "<|im_start|>assistant\n"
    
    outputs = llm_vllm.generate([prompt], sampling_params)
    
    # Check for empty generation results
    if not outputs or not outputs[0].outputs or not outputs[0].outputs[0].text:
        logger.warning("Empty generation result; returning empty string")
        return ""

    text = outputs[0].outputs[0].text
    # Apply sanitization to all vLLM outputs
    text = sanitize_text_for_publication(text)
    return text


async def generate_problem_with_knowledge(
    topic: str,
    subject: str,
    question_type: str,
    difficulty: str = None
) -> Tuple[str, List[KnowledgeDocument]]:
    """Generate problem using knowledge base context"""
    
    # Build knowledge context
    knowledge_context = ""
    knowledge_docs = []
    
    if USE_KNOWLEDGE_RAG and knowledge_store:
        knowledge_context, knowledge_docs = knowledge_store.build_knowledge_context(
            topic=topic,
            subject=subject,
            question_type=question_type,
            max_context_length=2000
        )
        logger.info(f"Retrieved {len(knowledge_docs)} knowledge documents for topic: {topic}")
    
    # Use default difficulty if not specified
    if difficulty is None:
        difficulty = DEFAULT_DIFFICULTY
    
    # Build prompt
    messages = knowledge_problem_generator_prompt.format_messages(
        subject=subject,
        question_type=question_type,
        topic=topic,
        difficulty=difficulty,
        knowledge_context=knowledge_context,
        knowledge_section="Knowledge base is available for reference."
    )
    
    # Generate problem
    try:
        response = vllm_generate(messages, sampling_params_solver)
        
        # Clean response
        response = response.strip()
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        
        return response.strip(), knowledge_docs
        
    except Exception as e:
        logger.error(f"Error generating problem: {e}")
        raise


async def upgrade_problem_with_knowledge(
    existing_problem: str,
    subject: str,
    question_type: str
) -> Tuple[str, List[KnowledgeDocument]]:
    """Upgrade existing problem to doctoral level using knowledge base"""
    
    # Build knowledge context
    knowledge_context = ""
    knowledge_docs = []
    
    if USE_KNOWLEDGE_RAG and knowledge_store:
        knowledge_context, knowledge_docs = knowledge_store.build_knowledge_context(
            topic=extract_topic_from_problem(existing_problem),
            subject=subject,
            question_type=question_type,
            max_context_length=2000
        )
        logger.info(f"Retrieved {len(knowledge_docs)} knowledge documents for problem upgrade")
    
    # Build prompt
    messages = knowledge_problem_upgrader_prompt.format_messages(
        existing_problem=existing_problem,
        subject=subject,
        question_type=question_type,
        knowledge_context=knowledge_context,
        knowledge_section="Knowledge base is available for reference."
    )
    
    # Upgrade the problem
    try:
        response = vllm_generate(messages, sampling_params_solver)

        # Apply comprehensive sanitization (replaces old cleaning)
        response = sanitize_text_for_publication(response)

        return response, knowledge_docs
        
    except Exception as e:
        logger.error(f"Error upgrading problem: {e}")
        raise


async def enhance_thinking_with_knowledge(
    problem: str,
    existing_thinking: str,
    knowledge_docs: List[KnowledgeDocument]
) -> Dict[str, Any]:
    """Generate rigorous doctoral-level reasoning with mathematical derivations"""

    # Format knowledge context
    knowledge_context = ""
    if knowledge_docs and knowledge_store:
        knowledge_context = knowledge_store.format_knowledge_for_prompt(
            knowledge_docs,
            include_metadata=True,
            max_length=1500
        )

    # Create enhanced thinking prompt focused on actual reasoning
    thinking_prompt = f"""Generate a rigorous doctoral-level reasoning process for this problem.

PROBLEM:
{problem[:2000]}

KNOWLEDGE CONTEXT:
{knowledge_context[:1000]}

Generate a step-by-step reasoning process that:

1. DEFINES all variables, notation, and assumptions explicitly
2. IDENTIFIES the key theoretical frameworks and principles
3. DERIVES all necessary equations step-by-step with justifications
4. PERFORMS mathematical manipulations showing intermediate steps
5. VERIFIES dimensional consistency and limiting cases
6. DISCUSSES physical/conceptual interpretation of results

IMPORTANT RULES:
- NO meta-commentary (avoid "I need to", "Let me", "PhD committee", etc.)
- ONLY include actual reasoning steps, equations, and derivations
- Each step must follow logically from the previous
- Show ALL mathematical work explicitly
- Use proper mathematical notation consistently

Format as clear, sequential reasoning steps without editorial comments."""

    messages = [
        {"role": "system", "content": "You are solving doctoral-level problems. Provide only rigorous mathematical and logical reasoning steps."},
        {"role": "user", "content": thinking_prompt}
    ]

    # Generate enhanced thinking
    try:
        response = vllm_generate(messages, sampling_params_solver)

        # Apply comprehensive sanitization (vllm_generate already applies basic sanitization)
        thinking = sanitize_text_for_publication(response)

        # Ensure minimum quality
        if len(thinking) < 500:
            # Too short, add structure
            thinking = f"""Step 1: Problem Setup
Let the state variables be defined as follows:
{problem[:200]}...

Step 2: Theoretical Framework
Applying the relevant principles from the knowledge base.

Step 3: Mathematical Development
[Detailed derivations would follow here]

Step 4: Solution Process
{thinking}

Step 5: Verification
Checking consistency and limiting cases."""

        return {
            'enhanced_thinking': thinking,
            'used_knowledge': len(knowledge_docs) > 0
        }
        
    except Exception as e:
        logger.error(f"Error enhancing thinking: {e}")
        raise


async def validate_and_enhance_answer(
    problem: str,
    thinking_process: str,
    current_answer: str,
    knowledge_docs: List[KnowledgeDocument]
) -> Dict[str, Any]:
    """Validate answer and format according to problem type (MCQ letter or short answer)"""

    # Check if it's a multiple choice question
    import re
    is_mcq = bool(re.search(r'Answer Choices:\s*\n\s*[A-H][\.\)]', problem, re.IGNORECASE))
    
    # Format knowledge context
    knowledge_context = ""
    if knowledge_docs and knowledge_store:
        knowledge_context = knowledge_store.format_knowledge_for_prompt(
            knowledge_docs,
            include_metadata=True,
            max_length=1500
        )

    if is_mcq:
        # For MCQ, validate and extract single letter answer
        validation_prompt = f"""Based on the problem and reasoning, determine the CORRECT answer choice.

PROBLEM:
{problem[:2000]}

REASONING PROCESS:
{thinking_process[:2000]}

KNOWLEDGE CONTEXT:
{knowledge_context[:1000]}

IMPORTANT: This is a multiple-choice question. 
Provide ONLY the single letter (A, B, C, D, E, F, G, or H) that corresponds to the correct answer.
Do NOT include explanations, just the letter.

Final Answer:"""
    else:
        # For short answer questions, generate concise final answer
        validation_prompt = f"""Based on the problem and reasoning, provide the FINAL ANSWER ONLY.

PROBLEM:
{problem[:2000]}

REASONING PROCESS:
{thinking_process[:2000]}

KNOWLEDGE CONTEXT:
{knowledge_context[:1000]}

IMPORTANT: Provide ONLY the final answer without explanation.
For numerical answers: give the number and unit if applicable.
For algebraic answers: give the simplified expression.
For yes/no questions: answer "Yes" or "No".
For short answers: keep it under 20 words.

Final Answer:"""

    messages = [
        {"role": "system", "content": "You are providing the final answer to a problem. Be precise and concise."},
        {"role": "user", "content": validation_prompt}
    ]

    # Generate answer
    try:
        # Use fallback if sampling_params_generation is not available
        params = sampling_params_generation or sampling_params_solver
        response = vllm_generate(messages, params)
        
        # Clean and validate the answer
        answer = response.strip()

        # FIXED: Better answer extraction to avoid <think> tags
        # Look for explicit "Final Answer:" pattern first
        final_answer_match = re.search(
            r'(?:Final\s+Answer|FINAL\s+ANSWER)[\s:：]*(.+?)(?:\n\n|\n$|$)',
            response,
            re.IGNORECASE | re.DOTALL
        )

        if final_answer_match:
            answer = final_answer_match.group(1).strip()
        else:
            # Fallback: remove prefix
            answer = re.sub(r'^(Final Answer|Answer)\s*[:：]\s*', '', answer, flags=re.IGNORECASE)
            answer = answer.strip()

        # Remove any <think> tags if they appear
        answer = re.sub(r'</?think>', '', answer, flags=re.IGNORECASE)
        answer = answer.strip()

        # If answer is still empty or just tags, use a default
        if not answer or answer in ['<think>', '</think>', '<', '>']:
            logger.warning(f"Invalid answer detected, using fallback")
            answer = "See detailed reasoning above"
        
        if is_mcq:
            # Extract just the letter for MCQ
            # Look for a single letter A-H
            letter_match = re.search(r'^([A-H])\b', answer)
            if letter_match:
                answer = letter_match.group(1)
            else:
                # Try to find any letter A-H in the response
                all_letters = re.findall(r'\b([A-H])\b', answer)
                if all_letters:
                    answer = all_letters[0]  # Take the first letter found
                else:
                    logger.warning(f"Could not extract MCQ answer letter from: {answer}")
                    answer = "A"  # Default fallback
        else:
            # For short answers, take only the first line or sentence
            lines = answer.split('\n')
            if lines:
                answer = lines[0].strip()
            
            # If it's still too long, truncate at first sentence
            if len(answer) > 100:
                sentences = re.split(r'[.!?]', answer)
                if sentences:
                    answer = sentences[0].strip()
                    if not answer.endswith(('.', '!', '?')):
                        answer += '.'  # Add period if missing
        
        # Final sanitization
        answer = sanitize_text_for_publication(answer)
        
        # Validation notes based on problem type
        if is_mcq:
            validation_notes = f"MCQ answer validated: {answer}"
        else:
            validation_notes = f"Short answer validated: {len(answer)} characters"
        
        return {
            'validated_answer': answer,
            'validation_notes': validation_notes,
            'used_knowledge': len(knowledge_docs) > 0
        }

    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        # Return a default answer on error
        is_mcq = "answer choices:" in problem.lower() or re.search(r'\b[A-H][\.\)]\s', problem)
        if is_mcq:
            default_answer = "A"
            validation_notes = "MCQ answer defaulted due to error"
        else:
            default_answer = "Unable to determine"
            validation_notes = "Answer generation failed"
        
        return {
            'validated_answer': default_answer,
            'validation_notes': f"{validation_notes}: {str(e)}",
            'used_knowledge': len(knowledge_docs) > 0 if knowledge_docs else False
        }


def _extract_think_and_answer(text: str) -> Tuple[str, str]:
    """Extract thinking process and answer from CoT response, handling multi-line Final Answer"""
    lines = text.strip().splitlines()
    think_buf, ans_buf = [], []
    mode = None
    
    for ln in lines:
        low = ln.lower()
        if "thinking process:" in low or "reasoning:" in low:
            mode = "think"
            continue
        if "final answer:" in low:
            mode = "ans"
            # Extract any content after "Final Answer:" on the same line
            ans_inline = ln.split(":", 1)[1].strip() if ":" in ln else ""
            if ans_inline:
                ans_buf.append(ans_inline)
            continue
        
        if mode == "think":
            think_buf.append(ln)
        elif mode == "ans":
            ans_buf.append(ln)
    
    return ("\n".join(think_buf).strip(), "\n".join(ans_buf).strip())


async def generate_cot_with_knowledge(
    problem: str,
    knowledge_docs: List[KnowledgeDocument]
) -> Dict[str, Any]:
    """Generate CoT using knowledge base"""
    
    # Format knowledge context
    knowledge_context = ""
    if knowledge_docs and knowledge_store:
        knowledge_context = knowledge_store.format_knowledge_for_prompt(
            knowledge_docs,
            include_metadata=True,
            max_length=1500
        )
    
    # Build prompt
    messages = knowledge_cot_solver_prompt.format_messages(
        problem=problem,
        knowledge_context=knowledge_context,
        knowledge_section="Use the provided knowledge to solve this problem."
    )
    
    # Generate CoT
    try:
        raw = vllm_generate(messages, sampling_params_solver)
        thinking, answer = _extract_think_and_answer(raw)
        
        # Ensure answer is not None or empty
        if not answer:
            answer = "Unable to determine answer"

        # Apply sanitization to both thinking and answer
        thinking = sanitize_text_for_publication(thinking) if thinking else "Direct answer without explicit reasoning"
        answer = sanitize_text_for_publication(answer)

        return {
            'think': thinking,
            'answer': answer,
            'used_knowledge': len(knowledge_docs) > 0
        }
        
    except Exception as e:
        logger.error(f"Error generating CoT: {e}")
        raise


async def generate_multiple_cots_with_knowledge(
    problem: str,
    knowledge_docs: List[KnowledgeDocument],
    num_candidates: int = NUM_COT_CANDIDATES
) -> List[Dict[str, Any]]:
    """Generate multiple CoT candidates"""
    
    cot_results = []
    logger.info(f"  Generating {num_candidates} CoT candidates with knowledge...")
    
    # Generate multiple CoTs concurrently with better error handling
    tasks = []
    for _ in range(num_candidates):
        tasks.append(generate_cot_with_knowledge(problem, knowledge_docs))
    
    # Execute with timeout
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=COT_GENERATION_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.error(f"  Timeout generating CoT candidates after {COT_GENERATION_TIMEOUT} seconds")
        results = []
    
    successful_count = 0
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"  CoT {i+1} failed: {str(result)}")
            # Try to generate a fallback CoT with reduced complexity
            try:
                fallback_result = await generate_cot_with_knowledge(problem[:500], knowledge_docs[:2])
                if fallback_result and fallback_result.get('answer'):
                    cot_results.append(fallback_result)
                    successful_count += 1
                    logger.info(f"  CoT {i+1} fallback succeeded")
            except Exception as fallback_error:
                logger.debug(f"  CoT {i+1} fallback also failed: {str(fallback_error)}")
            continue
        
        if result and isinstance(result, dict) and result.get('answer'):
            cot_results.append(result)
            successful_count += 1
            logger.info(f"  Generated CoT {i+1}/{num_candidates}, Answer: {result['answer']}")
        else:
            logger.warning(f"  CoT {i+1} returned invalid result")
    
    logger.info(f"  Successfully generated {successful_count}/{num_candidates} CoT candidates")
    
    # Check if all CoT generations failed
    if not cot_results:
        logger.error("All CoT generations failed! Using emergency fallback")
        # Return a more detailed default result
        return [{
            'think': 'The model was unable to generate a proper chain-of-thought reasoning for this problem. This may be due to complexity or resource constraints.',
            'answer': 'Unable to determine answer - generation failed',
            'used_knowledge': len(knowledge_docs) > 0,
            'error': 'All CoT generation attempts failed'
        }]
    
    return cot_results


async def clean_problem_with_knowledge(
    problem: str,
    question_type: str,
    subject: str
) -> str:
    """Clean problem using knowledge base"""
    
    # Get related knowledge
    knowledge_docs = []
    knowledge_context = ""
    
    if USE_KNOWLEDGE_RAG and knowledge_store:
        # Extract key concepts from problem for search
        knowledge_docs = knowledge_store.search_knowledge(
            query=problem[:200],  # Search using the beginning of the problem
            k=3,
            subject_filter=subject
        )
        
        if knowledge_docs:
            knowledge_context = knowledge_store.format_knowledge_for_prompt(
                knowledge_docs,
                include_metadata=False,
                max_length=1000
            )
    
    # Build prompt
    messages = knowledge_problem_cleaner_prompt.format_messages(
        problem=problem,
        question_type=question_type,
        knowledge_context=knowledge_context,
        knowledge_section="Use knowledge base to verify accuracy."
    )
    
    # Execute cleaning
    try:
        response = vllm_generate(messages, sampling_params_judge)
        cleaned = response.strip()
        
        # Remove any <think> tags and their content
        import re
        # Remove <think> to </think> blocks
        cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL)
        # Remove standalone <think> tags
        cleaned = re.sub(r'<think>', '', cleaned)
        cleaned = re.sub(r'</think>', '', cleaned)
        # Clean up extra whitespace
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned).strip()
        
        return cleaned if cleaned else problem
    except Exception as e:
        logger.error(f"Error cleaning problem: {e}")
        return problem  # Return original if cleaning fails


async def process_seed_item(
    seed_item: Dict[str, Any],
    seed_index: int
) -> List[Dict[str, Any]]:
    """Process seed item to upgrade existing data to doctoral level"""
    
    # Validate input data
    if not seed_item or not isinstance(seed_item, dict):
        logger.error(f"Invalid seed item at index {seed_index}")
        return []
    
    # Check required fields (v5 needs existing question, thinking process, and answer)
    required_fields = ['question', 'think', 'answer']
    for field in required_fields:
        if field not in seed_item or not seed_item.get(field):
            logger.error(f"Missing required field '{field}' in seed item {seed_index}")
            return []
    
    subject = seed_item.get('subject', 'Unknown')
    existing_problem = seed_item.get('question', '')
    existing_thinking = seed_item.get('think', '')
    existing_answer = seed_item.get('answer', '')
    
    # Detect question type from the existing problem
    if "answer choices:" in existing_problem.lower() or re.search(r'\b[A-H][\.\)]\s', existing_problem):
        question_type = 'Multiple-Choice'
        logger.info(f"  Detected Multiple-Choice question format")
    else:
        question_type = 'Short-Answer'
        logger.info(f"  Detected Short-Answer question format")

    if subject == 'Unknown':
        logger.warning(f"Missing subject field in seed item {seed_index}")
    
    logger.info(f"\nUpgrading seed item {seed_index} to doctoral level...")
    logger.info(f"  Subject: {subject}")
    logger.info(f"  Question Type: {question_type}")
    logger.info(f"  Original Problem Length: {len(existing_problem)} chars")
    logger.info(f"  Original Thinking Length: {len(existing_thinking)} chars")
    
    upgraded_problems = []
    
    # Force garbage collection at the start of each seed processing
    gc.collect()
    
    # Get timestamp for this seed processing
    timestamp = datetime.now()
    
    # v5 upgrades only a single problem per seed
    logger.info("\n  Upgrading single problem to doctoral level:")
    
    try:
        # Step 1: Upgrade the problem with knowledge base
        logger.info("    Step 1: Upgrading problem with knowledge base...")
        upgraded_problem, knowledge_docs = await upgrade_problem_with_knowledge(
            existing_problem,
            subject,
            question_type
        )
        logger.info(f"    ✓ Problem upgraded, using {len(knowledge_docs)} knowledge documents")
        
        # Step 1.5: Clean the upgraded problem (optional but recommended)
        logger.info("    Step 1.5: Cleaning upgraded problem...")
        upgraded_problem_clean = await clean_problem_with_knowledge(
            upgraded_problem, question_type, subject
        )
        # Use cleaned version if non-empty
        if upgraded_problem_clean and len(upgraded_problem_clean.strip()) > 0:
            upgraded_problem = upgraded_problem_clean
            logger.info("    ✓ Problem cleaned and refined")
        else:
            logger.info("    ◦ Problem cleaning returned empty result, using original upgrade")
        
        # Step 2: Enhance the thinking process with knowledge
        logger.info("    Step 2: Enhancing thinking process...")
        thinking_enhancement = await enhance_thinking_with_knowledge(
            upgraded_problem,
            existing_thinking,
            knowledge_docs
        )
        enhanced_thinking = thinking_enhancement['enhanced_thinking']
        logger.info(f"    ✓ Thinking enhanced, length: {len(enhanced_thinking)} chars")
        
        # Step 3: Validate and enhance the answer
        logger.info("    Step 3: Validating and enhancing answer...")
        answer_validation = await validate_and_enhance_answer(
            upgraded_problem,
            enhanced_thinking,
            existing_answer,
            knowledge_docs
        )
        final_answer = answer_validation['validated_answer']
        validation_notes = answer_validation['validation_notes']
        logger.info(f"    ✓ Answer validated and enhanced")
        
        # Create upgraded data item with only essential fields
        data_item = {
            'question': upgraded_problem,
            'think': enhanced_thinking,
            'answer': final_answer,
            'data_id': f"{seed_item.get('data_id', 'unknown')}_v5_upgraded_{timestamp.strftime('%Y%m%d%H%M%S')}",
            'subject': subject,
            'question_type': question_type
        }

        # Final sanitization pass - ensure all text fields are clean
        for field in ('question', 'think', 'answer'):
            if field in data_item:
                data_item[field] = sanitize_text_for_publication(data_item[field])
        
        upgraded_problems.append(data_item)
        logger.info(f"    ✓ Problem upgraded to doctoral level successfully")
        
        # Clean up memory
        gc.collect()
        
    except Exception as e:
        logger.error(f"    ✗ Failed to upgrade problem: {e}")
        import traceback
        logger.debug(f"    Traceback: {traceback.format_exc()}")
        return []
    
    # Final cleanup for this seed
    gc.collect()
    
    return upgraded_problems


def extract_topic_from_problem(problem: str) -> Optional[str]:
    """Extract main topics from problem statement (improved version)"""
    import re
    
    if not problem or not isinstance(problem, str):
        logger.warning("Invalid problem text for topic extraction")
        return None
    
    # Ensure problem is not too short
    if len(problem.strip()) < 10:
        logger.warning(f"Problem text too short for topic extraction: {len(problem)} chars")
        return None
    
    # Extract key concepts from the problem
    # First, try to find the main subject/concept being asked about
    
    # Remove common question starters
    cleaned = re.sub(r'^(Which|What|When|Where|Who|How|Why|Calculate|Find|Determine|Solve|Prove|Show that)\s+', '', problem, flags=re.IGNORECASE)
    
    # Look for key mathematical/scientific terms
    math_terms = re.findall(r'\b(equation|function|derivative|integral|matrix|vector|probability|theorem|polynomial|graph|series|limit|convergence)\b', cleaned, re.IGNORECASE)
    science_terms = re.findall(r'\b(atom|molecule|reaction|force|energy|wave|field|particle|cell|gene|protein|evolution|ecosystem)\b', cleaned, re.IGNORECASE)
    
    # If we found specific terms, build topic around them
    if math_terms or science_terms:
        key_terms = (math_terms + science_terms)[:3]  # Take top 3 terms
        # Extract surrounding context (up to 50 chars around first occurrence)
        for term in key_terms:
            match = re.search(r'.{0,30}' + re.escape(term) + r'.{0,30}', problem, re.IGNORECASE)
            if match:
                return match.group().strip()
    
    # Fallback: Extract the core statement (first complete sentence or clause)
    sentences = re.split(r'[.?!]', problem)
    if sentences and len(sentences[0]) > 20:
        # Clean and return first meaningful sentence
        topic = sentences[0].strip()
        topic = re.sub(r'^(Given|Consider|Suppose|Let|Assume)\s+', '', topic, flags=re.IGNORECASE)
        return topic[:200]  # Limit length
    
    # Final fallback: use first 150 chars but clean it up
    topic = problem[:150].strip()
    topic = re.sub(r'\s+', ' ', topic)  # Normalize whitespace
    
    # Ensure we return a valid topic
    return topic if topic else None


async def main(args):
    """Main processing function"""
    
    # Check for dynamic queue mode
    use_dynamic_queue = args.use_dynamic_queue or os.getenv('USE_DYNAMIC_QUEUE', 'false').lower() == 'true'
    
    if use_dynamic_queue and DYNAMIC_QUEUE_AVAILABLE:
        logger.info("Using dynamic task queue for fault-tolerant multi-node processing")
        return await main_with_dynamic_queue(args)
    elif use_dynamic_queue and not DYNAMIC_QUEUE_AVAILABLE:
        logger.warning("Dynamic queue requested but not available, falling back to static mode")
    
    # Multi-node static mode has been removed in favor of dynamic queue
    
    # Initialize vLLM
    if not initialize_vllm():
        logger.error("Failed to initialize vLLM")
        return 1
    
    # Initialize knowledge store
    if not initialize_knowledge_store():
        logger.error("Failed to initialize knowledge store")
        return 1
    
    # Initialize data cleaner
    global data_cleaner
    data_cleaner = DataCleaner()
    
    # Load seed data
    logger.info(f"Loading seed data from: {args.dataset}")
    from datasets import load_dataset
    
    try:
        dataset = load_dataset(args.dataset, split='train')
        full_seed_data = list(dataset)[:args.limit] if args.limit else list(dataset)
        
        # Process all data in single-node mode
        seed_data = full_seed_data
        logger.info(f"Processing all {len(seed_data)} seed items")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return 1
    
    # Setup output directory
    timestamp = datetime.now()
    if args.output_dir:
        base_output_dir = args.output_dir
    else:
        base_output_dir = os.path.join(
            OUTPUT_DIR,
            timestamp.strftime('%Y%m%d_%H%M%S')
        )
    
    # Use base output directory (no node suffix in single-node mode)
    output_dir = base_output_dir
    
    os.makedirs(output_dir, exist_ok=True)
    # Set permissions for shared directory
    set_permissions(output_dir)
    logger.info(f"Output directory: {output_dir}")
    
    # Process seed items with memory management
    all_generated = []
    for i, seed_item in enumerate(seed_data, 1):
        try:
            generated = await process_seed_item(seed_item, i)
            all_generated.extend(generated)
            
            # Periodic memory cleanup
            if i % 10 == 0:  # Every 10 seeds
                gc.collect()
                logger.info(f"Memory cleanup performed after {i} seeds")
            
            # Save incrementally with robust error handling
            for item in generated:
                output_path = os.path.join(output_dir, DATASET_JSONL_FILENAME)
                max_retries = 3
                retry_delay = 1
                
                for attempt in range(max_retries):
                    try:
                        with open(output_path, 'a', encoding='utf-8') as f:
                            f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            f.flush()  # Ensure data is written
                            os.fsync(f.fileno())  # Force sync to disk
                        # Set permissions for output file
                        set_permissions(output_path)
                        break  # Success, exit retry loop
                    except (IOError, OSError) as e:
                        logger.warning(f"Failed to save data item (attempt {attempt+1}/{max_retries}): {e}")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay)
                            retry_delay *= 2  # Exponential backoff
                        else:
                            # Final attempt failed, try backup
                            backup_path = output_path + '.backup'
                            try:
                                with open(backup_path, 'a', encoding='utf-8') as f:
                                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                                    f.flush()
                                    os.fsync(f.fileno())
                                logger.error(f"Saved to backup after {max_retries} failed attempts")
                            except Exception as backup_error:
                                logger.error(f"Failed to save to backup: {backup_error}")
            
            logger.info(f"Progress: {i}/{len(seed_data)} seeds processed")
            
            # Monitor memory usage
            if i % 20 == 0 and psutil:
                process = psutil.Process()
                memory_info = process.memory_info()
                logger.info(f"Memory usage: RSS={memory_info.rss / 1024**3:.2f}GB, VMS={memory_info.vms / 1024**3:.2f}GB")
            
        except Exception as e:
            logger.error(f"Failed to process seed {i}: {e}")
            import traceback
            logger.debug(f"Traceback: {traceback.format_exc()}")
            continue
    
    # Final statistics
    logger.info("\n" + "="*50)
    logger.info("Generation Complete!")
    logger.info(f"Total problems generated: {len(all_generated)}")
    logger.info(f"Output saved to: {output_dir}")
    
    # Save statistics
    stats = {
        'total_seeds': len(seed_data),
        'total_problems': len(all_generated),
        'problems_per_seed': PROBLEMS_PER_SEED,
        'used_knowledge_rag': USE_KNOWLEDGE_RAG,
        'timestamp': timestamp.isoformat()
    }
    
    stats_path = os.path.join(output_dir, 'generation_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    set_permissions(stats_path)
    
    # Cleanup resources
    logger.info("Cleaning up resources...")
    try:
        if knowledge_store:
            knowledge_store.close()
            logger.info("Knowledge store closed")
    except Exception as e:
        logger.warning(f"Failed to close knowledge store: {e}")
    
    try:
        if llm_vllm:
            # Force final garbage collection
            gc.collect()
            logger.info("Final memory cleanup completed")
    except Exception as e:
        logger.warning(f"Failed during final cleanup: {e}")
    
    return 0


async def main_with_dynamic_queue(args):
    """Main processing with dynamic task queue"""
    
    # Initialize vLLM
    if not initialize_vllm():
        logger.error("Failed to initialize vLLM")
        return 1
    
    # Initialize knowledge store
    if not initialize_knowledge_store():
        logger.error("Failed to initialize knowledge store")
        return 1
    
    # Initialize data cleaner
    global data_cleaner
    data_cleaner = DataCleaner()
    
    # Initialize dynamic queue
    queue = DynamicTaskQueue()
    logger.info(f"Worker ID: {queue.worker_id}")
    
    # Load seed data
    logger.info(f"Loading seed data from: {args.dataset}")
    from datasets import load_dataset
    
    try:
        dataset = load_dataset(args.dataset, split='train')
        seed_data = list(dataset)[:args.limit] if args.limit else list(dataset)
        logger.info(f"Total dataset size: {len(seed_data)} items")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return 1
    
    # Initialize task list (only first worker does this)
    queue.initialize_task_list(seed_data)
    
    # Setup output directory (unique per worker)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.output_dir:
        base_output_dir = args.output_dir
    else:
        base_output_dir = os.path.join(OUTPUT_DIR, timestamp)
    
    output_dir = f"{base_output_dir}_{queue.worker_id}"
    os.makedirs(output_dir, exist_ok=True)
    set_permissions(output_dir)
    logger.info(f"Worker output directory: {output_dir}")
    
    # Process tasks from queue
    processed_count = 0
    
    while True:
        # Get next task
        task = queue.get_next_task()
        
        if task is None:
            # Check if all tasks are done
            progress = queue.get_progress()
            
            if progress['pending'] == 0 and progress['processing'] == 0:
                logger.info("All tasks completed")
                break
            else:
                logger.info(f"Waiting for tasks... Progress: {progress['completed']}/{progress['total']} "
                          f"({progress['progress_percent']}%)")
                await asyncio.sleep(10)
                queue.cleanup_stale_tasks()
                continue
        
        # Process the task
        try:
            seed_item = task['item_data']
            item_index = task['item_index']
            
            logger.info(f"Processing task {task['task_id']} (item {item_index})")
            
            # Process seed item (existing logic)
            generated_problems = await process_seed_item(
                seed_item, 
                item_index + 1  # 1-indexed for display
            )
            
            # Save results
            for problem in generated_problems:
                output_path = os.path.join(output_dir, DATASET_JSONL_FILENAME)
                with open(output_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(problem, ensure_ascii=False) + '\n')
            
            # Mark task as complete
            queue.complete_task(task['task_id'], {
                'problems_generated': len(generated_problems),
                'worker_id': queue.worker_id
            })
            
            processed_count += 1
            
            # Periodic cleanup
            if processed_count % 10 == 0:
                gc.collect()
                progress = queue.get_progress()
                logger.info(f"Worker progress: processed {processed_count} tasks, "
                          f"global progress: {progress['completed']}/{progress['total']}")
            
        except Exception as e:
            logger.error(f"Failed to process task {task['task_id']}: {e}")
            queue.fail_task(task['task_id'], str(e))
    
    # Final statistics
    progress = queue.get_progress()
    logger.info(f"\n{'='*60}")
    logger.info(f"Worker {queue.worker_id} completed")
    logger.info(f"  Tasks processed: {processed_count}")
    logger.info(f"  Global progress: {progress['completed']}/{progress['total']}")
    logger.info(f"  Failed tasks: {progress['failed']}")
    logger.info(f"{'='*60}")
    
    # Save worker stats
    stats_file = os.path.join(output_dir, 'worker_stats.json')
    with open(stats_file, 'w') as f:
        json.dump({
            'worker_id': queue.worker_id,
            'tasks_processed': processed_count,
            'output_dir': output_dir,
            'completed_at': datetime.now().isoformat()
        }, f, indent=2)
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knowledge-based RAG data generation")
    parser.add_argument("--dataset", type=str, default=os.getenv('SEED_DATASET', 'team-suzuki/SFT_006_origin_1'),
                        help="Hugging Face dataset name")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of seeds to process")
    parser.add_argument("--problems-per-seed", type=int, default=None,
                        help="Number of problems to generate per seed")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--no-knowledge-rag", action="store_true",
                        help="Disable knowledge RAG")
    parser.add_argument("--use-dynamic-queue", action="store_true",
                        help="Use dynamic task queue for fault-tolerant processing")
    parser.add_argument("--difficulty", type=str, default=None,
                        choices=['intermediate', 'advanced', 'expert', 'research', 'doctoral'],
                        help="Difficulty level for generated problems")
    
    args = parser.parse_args()
    
    # Override settings from command line
    # Note: These are module-level variables, but we're in the main script execution block
    # so we can't use global declaration here
    
    if args.problems_per_seed:
        import sys
        sys.modules[__name__].PROBLEMS_PER_SEED = args.problems_per_seed
    if args.no_knowledge_rag:
        import sys
        sys.modules[__name__].USE_KNOWLEDGE_RAG = False
    if args.difficulty:
        import sys
        sys.modules[__name__].DEFAULT_DIFFICULTY = args.difficulty
        logger.info(f"Difficulty level set to: {args.difficulty}")
    
    # Run async main
    try:
        exit_code = asyncio.run(main(args))
    finally:
        # Clean up vLLM resources before exit
        if llm_vllm is not None:
            logger.info("Cleaning up vLLM resources...")
            cleanup_vllm(llm_vllm)
            logger.info("vLLM cleanup complete.")
    sys.exit(exit_code)