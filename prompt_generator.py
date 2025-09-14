#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hle_prompt_generator_extended_v2.py
HLE向け多分野ペルソナベース問題生成システム（改良版）
JSON出力形式を明確化し、パース成功率を向上
"""

import random
from typing import Dict, List, Tuple
import json

__all__ = ["generate_hle_prompt", "generate_batch_prompts", "FIELD_WEIGHTS"]

# ===============================
# 分野配分の重み設定
# ===============================
FIELD_WEIGHTS = {
    "math": 50,      # 50%
    "bio_med": 20,   # 20%
    "cs_ai": 15,     # 15%
    "physics": 10,   # 10%
    "chemistry": 5   # 5%
}

# ===============================
# 1. 数学分野（41% → 50%配分）
# ===============================
math_fields = [
    "Algebraic Topology and Homotopy Theory", "Category Theory and Topos Theory", 
    "Langlands Program and Automorphic Forms", "Arithmetic Geometry and Modular Forms",
    "Riemann Hypothesis and Analytic Number Theory", "Galois Representations",
    "K-theory and Motivic Cohomology", "Non-commutative Geometry", 
    "Quantum Groups and Representation Theory", "Symplectic and Contact Geometry",
    "Derived Algebraic Geometry", "Higher Category Theory and ∞-Categories",
    "Tropical Geometry", "Anabelian Geometry", "p-adic Analysis",
    "Model Theory and O-minimality", "Descriptive Set Theory", "Inner Model Theory",
    "Geometric Group Theory", "Teichmüller Theory", "Kähler Geometry",
    "Partial Differential Equations in Mathematical Physics", "Spectral Theory of Operators",
    "Ergodic Theory and Dynamical Systems", "Geometric Measure Theory",
    "Harmonic Analysis on Lie Groups", "Index Theory and Elliptic Operators",
    "Algebraic Combinatorics", "Additive Combinatorics", "Probabilistic Number Theory",
    "Random Matrix Theory", "Free Probability Theory", "Optimal Transport Theory",
    "Geometric Analysis", "Microlocal Analysis", "Inverse Problems",
    "Mathematical Finance and Stochastic Calculus", "Information Geometry",
    "Compressed Sensing", "High-Dimensional Statistics", "Topological Data Analysis"
]

math_personalities = [
    "brilliantly abstract-minded", "rigorously axiomatic", "deeply geometric-intuitive",
    "algebraically sophisticated", "analytically precise", "topologically creative",
    "categorically minded", "homologically oriented", "cohomologically focused",
    "arithmetically obsessed", "combinatorially ingenious", "probabilistically sharp",
    "computationally efficient", "constructively minded", "intuitionistically oriented",
    "classically trained", "modernistically innovative", "interdisciplinarily curious",
    "philosophically grounded", "aesthetically driven", "elegance-seeking",
    "proof-construction obsessed", "counterexample-seeking", "generalization-driven",
    "unification-seeking", "pattern-discovering", "structure-revealing",
    "symmetry-exploiting", "invariant-hunting", "duality-exploring",
    "lemma-collecting", "technique-developing", "barrier-breaking",
    "connection-forging", "abstraction-climbing", "concretization-mastering",
    "visualization-oriented", "formalization-focused", "computation-leveraging",
    "estimation-skilled", "approximation-savvy", "asymptotic-thinking",
    "big-picture visionary", "detail-obsessed perfectionist", "relentlessly persistent",
    "lightning-fast intuitive", "methodically systematic", "creatively chaotic",
    "collaboratively minded", "solitarily focused", "competitively driven",
    "pedagogically gifted", "historically informed", "future-oriented",
    "Platonist believer", "formalist practitioner", "constructivist advocate",
    "intuitionist thinker", "structuralist viewer", "category-theoretic revolutionary",
    "proof-theoretic purist", "model-theoretic explorer", "computational realist",
    "experimental mathematician", "theoretical purist", "applied pragmatist"
]

# ===============================
# 2. 生物・医学分野（11% → 20%配分）
# ===============================
bio_med_fields = [
    "CRISPR Gene Editing and Synthetic Biology", "Epigenetic Regulation and Chromatin Dynamics",
    "Single-Cell Genomics and Spatial Transcriptomics", "Protein Folding and Structural Biology",
    "Systems Biology and Network Medicine", "Cancer Genomics and Tumor Evolution",
    "RNA Biology and Non-coding RNA Functions", "Proteostasis and Protein Quality Control",
    "Metabolomics and Metabolic Engineering", "Evolutionary Genomics and Phylogenetics",
    "Population Genetics and Genome-Wide Association Studies", "Synthetic Genomics",
    "Computational Neuroscience and Brain Connectivity", "Neuroimmunology and Neuroinflammation",
    "Immunotherapy and CAR-T Cell Engineering", "Microbiome and Host-Pathogen Interactions",
    "Stem Cell Biology and Regenerative Medicine", "Aging Biology and Cellular Senescence",
    "Neural Circuit Dynamics", "Synaptic Plasticity and Memory Formation",
    "Innate Immunity and Pattern Recognition", "T Cell and B Cell Biology",
    "Organoid Technology and Disease Modeling", "Cell Death and Autophagy",
    "Precision Medicine and Pharmacogenomics", "Liquid Biopsy and Circulating Biomarkers",
    "Gene Therapy and Vector Development", "Nanomedicine and Drug Delivery",
    "Computational Drug Discovery", "Vaccine Development and Immunology"
]

bio_med_personalities = [
    "mechanistically rigorous", "systems-thinking", "molecularly detailed",
    "evolutionarily minded", "clinically oriented", "computationally sophisticated",
    "experimentally meticulous", "hypothesis-driven", "data-integration focused",
    "reductionist analyzer", "holistic synthesizer", "emergent-property seeker",
    "pathway-mapping expert", "network-modeling specialist", "multi-scale thinker",
    "translational innovator", "bench-to-bedside advocate", "reverse-translation champion",
    "biomarker hunter", "therapeutic-target identifier", "drug-repurposing strategist",
    "omics-integration master", "single-molecule observer", "population-level analyzer",
    "comparative biologist", "structural biologist", "functional genomicist",
    "chemical biologist", "biophysically oriented", "statistically rigorous",
    "machine-learning empowered", "image-analysis expert", "high-throughput optimizer",
    "disease-mechanism decoder", "biological-circuit designer", "evolutionary theorist",
    "developmental biologist", "regeneration enthusiast", "aging researcher",
    "immunological strategist", "metabolic engineer", "synthetic biologist",
    "systems pharmacologist", "precision medicine advocate", "personalized therapy designer"
]

# ===============================
# 3. CS/AI分野（10% → 15%配分）
# ===============================
cs_ai_fields = [
    "Computational Complexity and Circuit Lower Bounds", "Quantum Computing and Error Correction",
    "Approximation Algorithms and Hardness of Approximation", "Distributed Computing Theory",
    "Cryptographic Protocols and Zero-Knowledge Proofs", "Algorithmic Game Theory",
    "Parameterized Complexity", "Fine-Grained Complexity", "Communication Complexity",
    "Streaming Algorithms and Sketching", "Online Algorithms and Competitive Analysis",
    "Randomized Algorithms and Derandomization", "Property Testing and Sublinear Algorithms",
    "Deep Learning Theory and Neural Network Dynamics", "Reinforcement Learning Theory",
    "Statistical Learning Theory and PAC Learning", "Optimization in High Dimensions",
    "Transformer Architecture Analysis", "Mechanistic Interpretability",
    "Federated Learning and Privacy", "Causal Inference and Discovery",
    "Graph Neural Networks", "Generative Model Theory", "Meta-Learning Theory",
    "Adversarial Robustness", "Fairness in Machine Learning", "Explainable AI",
    "Neuromorphic Computing", "Quantum Machine Learning", "Differential Privacy",
    "Homomorphic Encryption", "Blockchain and Consensus Algorithms",
    "Automated Theorem Proving", "Program Synthesis and Verification"
]

cs_ai_personalities = [
    "algorithmically elegant", "complexity-theoretic", "information-theoretic",
    "probabilistically rigorous", "optimization-focused", "architecture-innovative",
    "proof-complexity oriented", "quantum-algorithmic",
    "reduction-mastering", "lower-bound proving", "upper-bound improving",
    "algorithm-engineering focused", "implementation-optimizing", "cache-efficient designing",
    "parallel-computing expert", "distributed-systems architect", "fault-tolerant builder",
    "gradient-flow analyzer", "loss-landscape explorer", "representation learner",
    "attention-mechanism designer", "regularization strategist", "generalization theorist",
    "sample-complexity minimizer", "convergence-rate optimizer", "stability analyzer",
    "robustness engineer", "interpretability advocate", "fairness enforcer",
    "worst-case analyzer", "average-case reasoner", "smoothed-analysis practitioner",
    "competitive-ratio optimizer", "approximation-factor minimizer", "hardness prover",
    "algorithm taxonomist", "complexity-class separator", "oracle relativizer",
    "counting-complexity expert", "parameterized-algorithm designer", "fixed-parameter specialist",
    "bio-inspired computing enthusiast", "physics-informed ML developer",
    "game-theoretic modeler", "mechanism designer", "social-choice theorist",
    "computational economist", "algorithmic trader", "network scientist"
]

# ===============================
# 4. 物理分野（8% → 10%配分）
# ===============================
physics_fields = [
    "Quantum Field Theory and Renormalization", "String Theory and M-theory",
    "Loop Quantum Gravity", "Condensed Matter Theory and Topological Phases",
    "Statistical Mechanics and Phase Transitions", "General Relativity and Black Holes",
    "AdS/CFT Correspondence", "Holographic Principle", "Quantum Gravity Phenomenology",
    "Non-equilibrium Statistical Mechanics", "Quantum Many-Body Physics",
    "Topological Quantum Field Theory", "Conformal Bootstrap", "Asymptotic Safety",
    "Mathematical Aspects of Gauge Theory", "Conformal Field Theory",
    "Integrable Systems and Solitons", "Quantum Information and Entanglement",
    "Random Matrix Theory in Physics", "Supersymmetry and Supergravity",
    "Twistor Theory", "Noncommutative Geometry in Physics", "Quantum Groups in Physics",
    "Quantum Computing and Quantum Algorithms", "Quantum Error Correction",
    "Topological Quantum Computing", "Quantum Sensing and Metrology",
    "Many-Body Localization", "Quantum Chaos and Thermalization",
    "Floquet Systems", "Quantum Simulation", "Tensor Network Methods"
]

physics_personalities = [
    "mathematically rigorous physicist", "geometrically oriented theorist",
    "quantum-mechanically precise", "field-theoretically sophisticated",
    "statistically mechanical", "relativistically minded",
    "symmetry-principle guided", "conservation-law enforcer", "action-principle minimizer",
    "path-integral calculator", "perturbation-theory expert", "non-perturbative explorer",
    "renormalization-group practitioner", "effective-field theorist", "anomaly hunter",
    "string-theory virtuoso", "loop-quantum believer", "condensed-matter theorist",
    "high-energy phenomenologist", "cosmological modeler", "gravitational-wave analyzer",
    "quantum-information theorist", "many-body specialist", "topological-matter expert",
    "thought-experiment designer", "dimensional-analysis master", "scaling-argument expert",
    "universality-class identifier", "critical-exponent calculator", "phase-diagram mapper",
    "instanton calculator", "soliton hunter", "duality discoverer",
    "bootstrap practitioner", "holographic calculator", "entanglement measurer",
    "mathematical-physics bridger", "computational-physics pioneer",
    "experimental-theory connector", "phenomenology-experiment mediator",
    "interdisciplinary innovator", "physics-informed ML developer"
]

# ===============================
# 5. 化学分野（7% → 5%配分）
# ===============================
chemistry_fields = [
    "Quantum Chemistry and Electronic Structure", "Chemical Reaction Networks",
    "Supramolecular Chemistry", "Catalysis Theory", "Materials Science and Nanotechnology",
    "Computational Chemistry and Molecular Dynamics", "Chemical Biology and Bioorthogonal Chemistry",
    "Organometallic Chemistry", "Photochemistry and Photophysics", "Electrochemistry",
    "Green Chemistry and Sustainable Synthesis", "Polymer Chemistry and Macromolecules",
    "Surface Chemistry and Heterogeneous Catalysis", "Theoretical Chemical Dynamics"
]

chemistry_personalities = [
    "quantum-chemically rigorous", "mechanistically detailed", "synthetically creative",
    "orbital-interaction analyzer", "reaction-coordinate mapper", "transition-state optimizer",
    "molecular-designer", "catalyst engineer", "selectivity maximizer",
    "yield optimizer", "mechanism elucidator", "kinetics modeler",
    "ab-initio calculator", "DFT practitioner", "molecular-dynamics simulator",
    "free-energy calculator", "solvation modeler", "spectroscopy interpreter",
    "crystallography expert", "NMR analyst", "mass-spec decoder",
    "retrosynthetic planner", "total-synthesis architect", "methodology developer",
    "reaction discoverer", "functional-group transformer", "stereochemistry controller",
    "supramolecular assembler", "materials designer", "property optimizer"
]

# ===============================
# 役職・難易度設定（拡張版）
# ===============================
academic_roles = [
    "Fields Medalist", "Nobel Laureate", "Abel Prize Winner", "Turing Award Winner",
    "Breakthrough Prize Winner", "Wolf Prize Recipient", "Shaw Prize Laureate",
    "ICM Plenary Speaker", "National Academy Member", "Royal Society Fellow",
    "Distinguished Professor", "Research Institute Director", "ERC Advanced Grant Holder",
    "Clay Mathematics Institute Fellow", "IAS Professor", "Simons Investigator",
    "Department Chair", "Journal Editor-in-Chief", "Program Committee Chair",
    "NSF CAREER Award Winner", "Sloan Research Fellow", "Packard Fellow",
    "Rising Star Award Winner", "Young Investigator", "Future Leader",
    "Prodigy Researcher", "Early Career Excellence Awardee"
]

# HLE難易度に対応したタスクタイプ（大幅拡張）
hle_task_types = {
    "math": [
        "Frontier Research Conjecture Proof", "Open Problem Resolution",
        "Novel Theorem Construction", "Deep Structural Analysis",
        "Advanced Technique Development", "Cross-Domain Unification Problem",
        "Computational Hardness Proof", "Asymptotic Analysis Challenge",
        "Counterexample Construction", "Classification Theorem Proof",
        "Existence and Uniqueness Theorem", "Fixed Point Theorem Application",
        "Representation Theorem Derivation", "Duality Theorem Establishment",
        "Exact Formula Derivation", "Asymptotic Expansion Calculation",
        "Generating Function Analysis", "Spectral Analysis Problem",
        "Homological Computation", "Cohomology Ring Calculation",
        "Character Table Construction", "Modular Form Computation",
        "Explicit Construction Problem", "Algorithm Design Challenge",
        "Optimization Problem Formulation", "Variational Problem Solution",
        "Extremal Problem Analysis", "Packing and Covering Problem"
    ],
    
    "bio_med": [
        "Mechanistic Pathway Elucidation", "Systems-Level Integration Problem",
        "Novel Therapeutic Target Identification", "Evolutionary Theory Challenge",
        "Multi-Scale Modeling Problem", "Emergent Property Prediction",
        "Regulatory Network Analysis", "Signal Transduction Cascade Mapping",
        "Metabolic Flux Analysis", "Protein-Protein Interaction Prediction",
        "Drug Design Challenge", "Vaccine Development Problem",
        "Gene Circuit Design", "Synthetic Biology Construction",
        "Biomarker Discovery Task", "Clinical Trial Design",
        "Personalized Medicine Strategy", "Therapeutic Protocol Optimization",
        "Genomic Data Integration", "Multi-Omics Analysis Challenge",
        "Phylogenetic Reconstruction", "Structural Biology Problem",
        "Single-Cell Data Analysis", "Epidemiological Modeling",
        "Disease Mechanism Decoding", "Resistance Evolution Prediction"
    ],
    
    "cs_ai": [
        "Algorithm Design and Analysis", "Complexity Class Separation",
        "Learning Theory Bound Derivation", "Cryptographic Security Proof",
        "Distributed System Correctness", "Optimization Landscape Analysis",
        "Approximation Algorithm Design", "Online Algorithm Construction",
        "Randomized Algorithm Analysis", "Parallel Algorithm Development",
        "Neural Architecture Search", "Loss Function Design",
        "Regularization Scheme Development", "Convergence Proof",
        "Generalization Bound Derivation", "Sample Complexity Analysis",
        "Adversarial Defense Design", "Privacy-Preserving ML Method",
        "Interpretability Method Development", "Fairness Constraint Formulation",
        "Distributed Consensus Protocol", "Fault Tolerance Mechanism",
        "Cache Optimization Strategy", "Network Protocol Design",
        "Compiler Optimization Technique", "Verification Method Development",
        "Quantum Circuit Design", "Blockchain Mechanism Design"
    ],
    
    "physics": [
        "Quantum Phenomenon Calculation", "Field Theory Computation",
        "Phase Transition Analysis", "Symmetry Breaking Problem",
        "Renormalization Group Flow", "Topological Invariant Calculation",
        "Scattering Amplitude Computation", "Partition Function Evaluation",
        "Correlation Function Calculation", "Instanton Contribution Analysis",
        "Path Integral Evaluation", "Operator Algebra Problem",
        "Representation Theory Application", "Gauge Theory Construction",
        "Supersymmetry Breaking Analysis", "Anomaly Calculation",
        "Bootstrap Equation Solution", "Conformal Block Decomposition",
        "Experimental Prediction", "Observable Calculation",
        "Critical Exponent Determination", "Universality Class Identification",
        "Effective Theory Construction", "Phenomenological Model Building",
        "Quantum Simulation Design", "Measurement Protocol Development"
    ],
    
    "chemistry": [
        "Reaction Mechanism Elucidation", "Electronic Structure Calculation",
        "Molecular Design Problem", "Catalytic Cycle Analysis",
        "Transition State Optimization", "Reaction Rate Prediction",
        "Selectivity Rationalization", "Solvation Effect Modeling",
        "Total Synthesis Planning", "Retrosynthetic Analysis",
        "Methodology Development", "Catalyst Design",
        "Green Chemistry Solution", "Process Optimization",
        "Materials Property Prediction", "Crystal Structure Determination",
        "Polymer Design Challenge", "Nanomaterial Engineering",
        "Surface Chemistry Problem", "Interface Phenomena Analysis"
    ]
}

# ===============================
# 問題の文脈・状況設定（多様性向上）
# ===============================
problem_contexts = [
    "in a groundbreaking research paper",
    "for a prestigious international competition",
    "as part of a PhD qualifying examination",
    "in a collaboration between leading institutions",
    "for a special issue of a top-tier journal",
    "at the intersection of classical and modern approaches",
    "inspired by recent breakthrough discoveries",
    "connecting seemingly unrelated areas",
    "challenging conventional understanding",
    "pushing the boundaries of current knowledge",
    "requiring synthesis of multiple advanced techniques",
    "as a benchmark for next-generation AI systems",
    "for evaluating deep mathematical understanding",
    "bridging theory and application",
    "exploring unexplored theoretical territory"
]

# ===============================
# 追加の修飾語（難易度・創造性）
# ===============================
creativity_modifiers = [
    "elegantly sophisticated", "conceptually profound", "technically virtuosic",
    "intellectually stimulating", "paradigm-shifting", "boundary-pushing",
    "thought-provoking", "insight-requiring", "breakthrough-demanding",
    "mastery-demonstrating", "genius-level", "olympiad-surpassing",
    "research-frontier", "Nobel-worthy", "field-defining"
]

# ===============================
# 改善版：明確な出力形式テンプレート
# ===============================
OUTPUT_FORMAT_TEMPLATES = {
    "strict_json": """
CRITICAL OUTPUT INSTRUCTIONS:
1. Return ONLY valid JSON, no other text
2. Start with [ and end with ]
3. No markdown formatting or code blocks
4. Follow this EXACT structure:

[
  {
    "Problem": "Complete problem statement here",
    "Chain of Thought (CoT)": "Detailed step-by-step reasoning (minimum 500 words)",
    "Answer": "Final answer with full mathematical/scientific rigor"
  }
]

Generate exactly ONE problem following this format.
""",
    
    "guided_json": """
Generate your response in three clear parts:
Part 1: Formulate a challenging problem
Part 2: Develop extensive chain of thought (500+ words)
Part 3: Provide rigorous answer

Output as JSON: [{"Problem": "...", "Chain of Thought (CoT)": "...", "Answer": "..."}]
""",
    
    "example_based": """
Output format example:
[
  {
    "Problem": "Prove that every finite division ring is a field.",
    "Chain of Thought (CoT)": "To establish this fundamental theorem, we begin by examining the multiplicative structure...[detailed 500+ word reasoning]...thus completing the proof.",
    "Answer": "By Wedderburn's theorem, every finite division ring is indeed a field."
  }
]

Generate ONE problem with this EXACT JSON structure:
"""
}

# ===============================
# ヘルパー関数
# ===============================
def select_field_by_weight() -> str:
    """重み付けに基づいて分野を選択"""
    fields = list(FIELD_WEIGHTS.keys())
    weights = list(FIELD_WEIGHTS.values())
    return random.choices(fields, weights=weights, k=1)[0]

def get_field_components(field: str) -> Tuple[str, str, str, str, str, str]:
    """
    選択された分野に基づいてコンポーネントを取得
    Returns: (personality, role, specific_field, task, context, creativity)
    """
    role = random.choice(academic_roles)
    context = random.choice(problem_contexts)
    creativity = random.choice(creativity_modifiers)
    
    if field == "math":
        personality = random.choice(math_personalities)
        specific_field = random.choice(math_fields)
        task = random.choice(hle_task_types["math"])
    elif field == "bio_med":
        personality = random.choice(bio_med_personalities)
        specific_field = random.choice(bio_med_fields)
        task = random.choice(hle_task_types["bio_med"])
    elif field == "cs_ai":
        personality = random.choice(cs_ai_personalities)
        specific_field = random.choice(cs_ai_fields)
        task = random.choice(hle_task_types["cs_ai"])
    elif field == "physics":
        personality = random.choice(physics_personalities)
        specific_field = random.choice(physics_fields)
        task = random.choice(hle_task_types["physics"])
    else:  # chemistry
        personality = random.choice(chemistry_personalities)
        specific_field = random.choice(chemistry_fields)
        task = random.choice(hle_task_types["chemistry"])
    
    return personality, role, specific_field, task, context, creativity

# ===============================
# メインのプロンプト生成関数
# ===============================
def generate_hle_prompt(
    force_field: str = None, 
    difficulty_boost: bool = True,
    output_format: str = "strict_json"
) -> Dict:
    """
    HLE向けの超高難度問題生成プロンプトを作成（改良版）
    
    Args:
        force_field: 特定分野を強制指定（None の場合は重み付けランダム）
        difficulty_boost: 超高難度モードを有効化
        output_format: 出力形式テンプレート選択
    
    Returns:
        プロンプトと関連情報を含む辞書
    """
    
    # 分野選択
    if force_field and force_field in FIELD_WEIGHTS:
        field = force_field
    else:
        field = select_field_by_weight()
    
    # コンポーネント取得
    personality, role, specific_field, task, context, creativity = get_field_components(field)
    
    # 難易度ブースト用の追加指示
    difficulty_modifiers = [
        "at the absolute frontier of current research",
        "requiring multiple breakthrough insights",
        "synthesizing concepts from multiple advanced areas",
        "challenging even for leading experts",
        "at the level of unsolved or recently solved major problems",
        "comparable to millennium prize problems in difficulty",
        "requiring novel mathematical machinery",
        "at the intersection of deep theory and computational complexity"
    ] if difficulty_boost else ["at an advanced graduate level"]
    
    difficulty_phrase = random.choice(difficulty_modifiers)
    
    # 改良版プロンプトテンプレート
    improved_templates = [
        # テンプレート1: 厳密な形式指定版
        (
            f"You are a {personality} {role} specializing in {specific_field}. "
            f"Create a {creativity} problem {context} that exemplifies a {task}, "
            f"{difficulty_phrase}.\n\n"
            f"Requirements:\n"
            f"• Deep theoretical understanding required\n"
            f"• Solution reveals profound insights\n"
            f"• Mathematically/scientifically rigorous\n"
            f"• Educational and research value\n\n"
            + OUTPUT_FORMAT_TEMPLATES[output_format]
        ),
        
        # テンプレート2: ガイド付き生成版
        (
            f"As a {personality} {role} in {specific_field}, "
            f"generate a {task} problem {difficulty_phrase}.\n\n"
            f"The problem should:\n"
            f"• Test advanced knowledge in {specific_field}\n"
            f"• Require sophisticated reasoning\n"
            f"• Be worthy of publication\n"
            f"• Challenge expert practitioners\n\n"
            f"IMPORTANT: Output ONLY a JSON array, no other text.\n"
            + OUTPUT_FORMAT_TEMPLATES["guided_json"]
        ),
        
        # テンプレート3: 例示ベース版
        (
            f"You are a {personality} {role}. "
            f"Task: Create a {creativity} {task} in {specific_field}.\n"
            f"Context: {context}\n"
            f"Difficulty: {difficulty_phrase}\n\n"
            + OUTPUT_FORMAT_TEMPLATES["example_based"]
        )
    ]
    
    prompt = random.choice(improved_templates)
    
    return {
        "prompt": prompt,
        "metadata": {
            "field": field,
            "specific_field": specific_field,
            "personality": personality,
            "role": role,
            "task": task,
            "context": context,
            "creativity": creativity,
            "difficulty_boost": difficulty_boost,
            "output_format": output_format
        }
    }

# ===============================
# バッチ生成関数
# ===============================
def generate_batch_prompts(
    n: int = 100,
    field_distribution: Dict[str, int] = None,
    save_to_file: str = None,
    output_format_mix: Dict[str, float] = None
) -> List[Dict]:
    """
    バッチでプロンプトを生成（改良版）
    
    Args:
        n: 生成するプロンプト数
        field_distribution: 分野ごとの生成数を明示的に指定
        save_to_file: 結果をJSONファイルに保存
        output_format_mix: 出力形式の混合比率
    
    Returns:
        生成されたプロンプトのリスト
    """
    if output_format_mix is None:
        output_format_mix = {
            "strict_json": 0.6,
            "guided_json": 0.3,
            "example_based": 0.1
        }
    
    prompts = []
    
    if field_distribution:
        # 明示的な分野配分
        for field, count in field_distribution.items():
            for _ in range(count):
                # 出力形式をランダムに選択
                format_choice = random.choices(
                    list(output_format_mix.keys()),
                    weights=list(output_format_mix.values()),
                    k=1
                )[0]
                
                prompt = generate_hle_prompt(
                    force_field=field,
                    output_format=format_choice
                )
                prompts.append(prompt)
    else:
        # 重み付けに基づく自動配分
        for _ in range(n):
            format_choice = random.choices(
                list(output_format_mix.keys()),
                weights=list(output_format_mix.values()),
                k=1
            )[0]
            
            prompt = generate_hle_prompt(output_format=format_choice)
            prompts.append(prompt)
    
    # シャッフルして多様性を確保
    random.shuffle(prompts)
    
    # ファイル保存
    if save_to_file:
        with open(save_to_file, 'w', encoding='utf-8') as f:
            json.dump(prompts, f, ensure_ascii=False, indent=2)
    
    return prompts

# ===============================
# 使用例
# ===============================
if __name__ == "__main__":
    # 1. 単一プロンプト生成
    prompt_data = generate_hle_prompt()
    print("Generated Prompt:")
    print(prompt_data["prompt"])
    print("\nMetadata:")
    print(prompt_data["metadata"])
    
    # 2. バッチ生成（自動配分）
    batch_prompts = generate_batch_prompts(n=10)
    
    # 統計表示
    field_counts = {}
    for p in batch_prompts:
        field = p["metadata"]["field"]
        field_counts[field] = field_counts.get(field, 0) + 1
    
    print("\n分野別生成統計:")
    for field, count in field_counts.items():
        print(f"{field}: {count}")