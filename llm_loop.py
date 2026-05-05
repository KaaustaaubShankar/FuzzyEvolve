"""LLM loop scaffold for steps 1-5.

Step 1:
- Create 4 islands with independent archives.
- Initialize each population with random tree configurations.
- Ensure generated configs are parseable by TSKFuzzyTree.

Step 2:
- Evaluate initialized individuals and record:
    - rmse
    - training_time_sec
    - interpretability_score

Step 4:
- Execute proposed programs and collect scalar fitness plus multi-objective
    feedback, including parameter_count and training_time.

Step 5:
- Archive the multi-objective assessment, migrate individuals between islands,
    and maintain a rolling meta-scratchpad that is appended to mutation prompts.
"""

import json
import math
import os
import hashlib
import random
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import tqdm

try:
    from fuzzy_tree.tree import TSKFuzzyTree
except ModuleNotFoundError:
    TSKFuzzyTree = None

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    from sklearn.preprocessing import MinMaxScaler
except ModuleNotFoundError:
    MinMaxScaler = None


# ------------------------------------------------------------------
# Evolution structures
# ------------------------------------------------------------------

@dataclass
class Individual:
    id: str
    program: Dict
    fitness: Optional[float] = None
    offspring_count: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class LLMModelStats:
    pulls: int = 0
    reward_sum: float = 0.0


@dataclass
class MetaScratchpad:
    text: str = ""
    generation: int = 0


class Archive:
    def __init__(self):
        self.entries: List[Individual] = []

    def add(self, ind: Individual):
        self.entries.append(ind)

    def __len__(self):
        return len(self.entries)


# ------------------------------------------------------------------
# Random tree generator
# ------------------------------------------------------------------

class RandomTreeGenerator:
    def __init__(self, feature_names, num_mf=2, max_branching=4, seed=None):
        self.feature_names = list(feature_names)
        self.num_mf = num_mf
        self.max_branching = max(2, max_branching)

        self.random = random.Random(seed)

        self.nodes: List[Dict] = []
        self.layer_counters: Dict[int, int] = {}

    def _make_node_id(self, layer):
        idx = self.layer_counters.get(layer, 0)
        self.layer_counters[layer] = idx + 1
        return f"L{layer}_node_{idx}"

    def _total_rules(self, num_inputs):
        return int(math.pow(self.num_mf, num_inputs))

    def _random_order(self):
        # 50% zero-order
        # 50% first-order
        return self.random.choice([0, 1])

    def _create_node(self, layer, children):
        node_id = self._make_node_id(layer)

        node = {
            "node_id": node_id,
            "layer": layer,
            "tsk_config": {
                "order": self._random_order()
            },
            "input_mapping": [
                {
                    "source": child,
                    "num_mf": self.num_mf
                }
                for child in children
            ],
            "rule_base_meta": {
                "total_rules": self._total_rules(len(children))
            }
        }

        self.nodes.append(node)
        return node_id

    def build(self, tree_id="random_fis"):
        current_level = list(self.feature_names)
        layer = 0

        while len(current_level) > 1:
            self.random.shuffle(current_level)

            next_level = []
            i = 0

            while i < len(current_level):
                remaining = len(current_level) - i

                if remaining == 1:
                    next_level.append(current_level[i])
                    i += 1
                    continue

                branch_size = self.random.randint(
                    2,
                    min(self.max_branching, remaining)
                )

                children = current_level[i : i + branch_size]

                node_id = self._create_node(
                    layer=layer,
                    children=children,
                )

                next_level.append(node_id)
                i += branch_size

            current_level = next_level
            layer += 1

        return {"tree_id": tree_id, "nodes": self.nodes}


def _is_internal_node_id(source: str) -> bool:
    return source.startswith("L") and "_node_" in source


def extract_raw_features_from_seed_config(seed_config: Dict) -> List[str]:
    features: List[str] = []
    for node in seed_config.get("nodes", []):
        for mapping in node.get("input_mapping", []):
            source = mapping.get("source", "")
            if source and not _is_internal_node_id(source):
                features.append(source)

    # Preserve order and de-duplicate.
    seen = set()
    ordered = []
    for feat in features:
        if feat not in seen:
            seen.add(feat)
            ordered.append(feat)
    return ordered


def is_parseable_tree_config(config: Dict) -> bool:
    # Preferred: parse with the project parser.
    if TSKFuzzyTree is not None:
        try:
            TSKFuzzyTree(config)
            return True
        except Exception:
            return False

    # Fallback: structural validation when optional deps (e.g. jax) are missing.
    nodes = config.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return False

    node_ids = set()
    for node in nodes:
        node_id = node.get("node_id")
        if not node_id or node_id in node_ids:
            return False
        node_ids.add(node_id)

        if "layer" not in node or "tsk_config" not in node or "input_mapping" not in node:
            return False

        mappings = node.get("input_mapping", [])
        if not mappings:
            return False
        for mapping in mappings:
            if "source" not in mapping or "num_mf" not in mapping:
                return False

    # Source references to internal nodes must exist.
    for node in nodes:
        for mapping in node.get("input_mapping", []):
            source = mapping.get("source", "")
            if _is_internal_node_id(source) and source not in node_ids:
                return False

    return True


def compute_interpretability_score(config: Dict) -> float:
    nodes = config.get("nodes", [])
    if not nodes:
        return 0.0

    node_count = len(nodes)
    total_rules = 0
    root_order_bonus = 0.0

    max_layer = max(node.get("layer", 0) for node in nodes)
    for node in nodes:
        total_rules += int(node.get("rule_base_meta", {}).get("total_rules", 0))
        if node.get("layer", 0) == max_layer and node.get("tsk_config", {}).get("order", 1) == 0:
            root_order_bonus = 0.15

    # Higher is better, bounded [0, 1].
    complexity_penalty = 0.02 * node_count + 0.005 * total_rules
    score = max(0.0, min(1.0, 1.0 - complexity_penalty + root_order_bonus))
    return round(score, 4)


def count_parameters(config: Dict) -> int:
    total = 0
    for node in config.get("nodes", []):
        total_rules = int(node.get("rule_base_meta", {}).get("total_rules", 0))
        order = int(node.get("tsk_config", {}).get("order", 1))
        input_count = len(node.get("input_mapping", []))
        if order == 0:
            total += total_rules
        else:
            total += total_rules * (input_count + 1)
    return int(total)


def evaluate_tree_config_proxy(config: Dict, seed: int) -> float:
    """Proxy RMSE for step-2 scaffolding.

    This is a deterministic structural proxy so step 2 can run without a
    full training pipeline in this file.
    """
    rng = random.Random(seed)
    nodes = config.get("nodes", [])
    node_count = len(nodes)
    total_rules = sum(int(n.get("rule_base_meta", {}).get("total_rules", 0)) for n in nodes)
    depth = max((n.get("layer", 0) for n in nodes), default=0) + 1

    rmse = 4.5 + 0.03 * total_rules + 0.2 * depth + 0.02 * node_count
    rmse += rng.uniform(-0.15, 0.15)
    return round(max(0.0, rmse), 4)


def execute_and_evaluate_program(config: Dict, seed: int) -> Dict[str, float]:
    """Execute a tree config and collect scalar plus multi-objective feedback.

    Train once, save the trained tree, and reuse the saved metrics on later
    evaluations of the same config.
    """
    cache_key = canonical_config_key(config)
    cache_dir = Path("outputs/trained_models") / cache_key

    cached_metrics = load_cached_metrics(cache_dir)
    if cached_metrics is not None:
        cached_metrics = dict(cached_metrics)
        cached_metrics["used_cache"] = True
        cached_metrics["trained_model_path"] = str(cache_dir / "trained_tree.json")
        return cached_metrics

    started = time.perf_counter()
    allow_proxy_fallback = os.getenv("GA_ALLOW_PROXY_FALLBACK", "0") == "1"

    try:
        trained_tree, trained_metrics = train_tree_config(config, seed=seed)
        training_time_sec = time.perf_counter() - started
        trained_metrics["training_time_sec"] = round(training_time_sec, 6)
        trained_metrics["used_cache"] = False

        save_trained_tree(config, cache_dir, trained_metrics, tree=trained_tree)

        trained_metrics["trained_model_path"] = str(cache_dir / "trained_tree.json")
        return trained_metrics
    except Exception as exc:
        if not allow_proxy_fallback:
            raise RuntimeError(
                "GA training failed during concrete model training. "
                "Set GA_ALLOW_PROXY_FALLBACK=1 to use structural proxy fallback."
            ) from exc

        # Fallback to deterministic proxy if the training stack is unavailable.
        training_time_sec = time.perf_counter() - started
        rmse = evaluate_tree_config_proxy(config, seed=seed)
        parameter_count = count_parameters(config)
        interpretability = compute_interpretability_score(config)
        fitness = round((1.0 / (1.0 + rmse)),6)
        metrics = {
            "rmse": rmse,
            "training_time_sec": round(training_time_sec, 6),
            "parameter_count": float(parameter_count),
            "interpretability_score": interpretability,
            "fitness": fitness,
            "used_cache": False,
            "fallback_proxy": True,
            "fallback_reason": str(exc),
            "trained_model_path": str(cache_dir / "trained_tree.json"),
        }
        save_trained_tree(config, cache_dir, metrics, tree=None)
        return metrics


def _extract_first_json_object(text: str) -> Optional[Dict]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


class LLMEnsembleUCB1:
    def __init__(self, models: List[str], features: List[str], num_mf: int = 2, max_branching: int = 4, seed: int = 0):
        self.models = models
        self.features = features
        self.num_mf = num_mf
        self.max_branching = max_branching
        self.rng = random.Random(seed)
        self.stats: Dict[str, LLMModelStats] = {m: LLMModelStats() for m in models}
        self.meta_scratchpad = MetaScratchpad()

    def select_model(self) -> str:
        for model in self.models:
            if self.stats[model].pulls == 0:
                return model

        total_pulls = sum(s.pulls for s in self.stats.values())
        best_model = self.models[0]
        best_ucb = float("-inf")

        for model in self.models:
            s = self.stats[model]
            avg_reward = s.reward_sum / s.pulls
            bonus = math.sqrt(2.0 * math.log(max(1, total_pulls)) / s.pulls)
            ucb = avg_reward + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_model = model
        return best_model

    def update_reward(self, model: str, reward: float):
        s = self.stats[model]
        s.pulls += 1
        s.reward_sum += max(0.0, reward)

    def set_meta_scratchpad(self, text: str, generation: int):
        self.meta_scratchpad.text = text
        self.meta_scratchpad.generation = generation

    def _build_mutation_prompt(self, island_name: str, mutation_mode: str, parent: Individual, top5: List[Individual]) -> str:
        top_payload = []
        for ind in top5:
            top_payload.append(
                {
                    "id": ind.id,
                    "fitness": ind.fitness,
                    "metrics": ind.metrics,
                    "program": ind.program,
                }
            )

        payload = {
            "task": "Propose one NEW child fuzzy-tree JSON config.",
            "constraints": [
                "Return valid JSON only.",
                "Output format: {\"mode\": ..., \"child_config\": {...}, \"notes\": ...}",
                "child_config must include tree_id and nodes.",
                "nodes must include node_id, layer, tsk_config.order, input_mapping, rule_base_meta.total_rules.",
                "References in input_mapping.source to internal nodes must exist.",
                "Use the 8 raw concrete input features already present in provided programs.",
            ],
            "island": island_name,
            "requested_mode": mutation_mode,
            "sampled_parent": {
                "id": parent.id,
                "fitness": parent.fitness,
                "metrics": parent.metrics,
                "program": parent.program,
            },
            "top5_in_island": top_payload,
            "meta_scratchpad": {
                "generation": self.meta_scratchpad.generation,
                "text": self.meta_scratchpad.text,
            },
        }
        return json.dumps(payload)

    def _call_openrouter(self, model: str, prompt: str) -> Optional[Dict]:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return None

        req_body = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a mutation engine for fuzzy-tree JSON configs. Return JSON only.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0.8,
        }

        cmd = [
            "curl",
            "-sS",
            "https://openrouter.ai/api/v1/chat/completions",
            "-H",
            f"Authorization: Bearer {api_key}",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(req_body),
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except Exception:
            return None

        if proc.returncode != 0:
            return None

        try:
            data = json.loads(proc.stdout)
            content = data["choices"][0]["message"]["content"]
        except Exception:
            return None

        parsed = _extract_first_json_object(content)
        if not isinstance(parsed, dict):
            return None
        return parsed

    def propose_child(self, island_name: str, parent: Individual, top5: List[Individual]) -> (str, Optional[Dict], str):
        model = self.select_model()
        mutation_mode = self.rng.choice(["diff", "full_rewrite", "crossover"])
        prompt = self._build_mutation_prompt(island_name, mutation_mode, parent, top5)
        response = self._call_openrouter(model, prompt)
        if not response:
            return model, None, mutation_mode

        child = response.get("child_config")
        if not isinstance(child, dict):
            return model, None, mutation_mode

        if not is_parseable_tree_config(child):
            return model, None, mutation_mode

        return model, child, mutation_mode


# ------------------------------------------------------------------
# Island
# ------------------------------------------------------------------

class Island:
    def __init__(
        self,
        name: str,
        strategy: str,
        feature_names: List[str],
        size: int = 10,
        num_mf: int = 2,
        max_branching: int = 4,
        seed: int = 0,
        archive: Optional[Archive] = None,
    ):
        self.name = name
        self.strategy = strategy
        self.feature_names = feature_names
        self.num_mf = num_mf
        self.max_branching = max_branching
        self.seed = seed
        self.rng = random.Random(seed)
        # Allow sharing an Archive instance between islands (e.g., initial common archive)
        self.archive = archive if archive is not None else Archive()
        self.population: List[Individual] = []
        self.metrics_log: List[Dict] = []
        self.offspring_log: List[Dict] = []
        self.archive_log: List[Dict] = []

        self._init_population(size)

    def _random_tree_program(self, idx: int) -> Dict:
        # Keep trying until a parseable config is produced.
        for attempt in range(30):
            tree = RandomTreeGenerator(
                feature_names=self.feature_names,
                num_mf=self.num_mf,
                max_branching=self.max_branching,
                seed=self.rng.randint(0, 10_000_000),
            ).build(tree_id=f"{self.name}_ind_{idx}_a{attempt}")
            if is_parseable_tree_config(tree):
                return tree

        raise RuntimeError(f"Failed to create parseable tree for island={self.name}, idx={idx}")

    def _init_population(self, size: int):
        for i in range(size):
            ind = Individual(
                id=str(uuid.uuid4()),
                program=self._random_tree_program(i),
            )

            self.population.append(ind)
            self.archive.add(ind)

    def evaluate_all(self):
        for ind in tqdm.tqdm(self.population, desc="Evaluating individuals", unit="individual"):
            self._evaluate_individual(ind)

    def _evaluate_individual(self, ind: Individual):
        metrics = execute_and_evaluate_program(ind.program, seed=hash(ind.id) % 1_000_000)
        ind.metrics = {
            "rmse": float(metrics["rmse"]),
            "training_time_sec": float(metrics["training_time_sec"]),
            "parameter_count": float(metrics["parameter_count"]),
            "interpretability_score": float(metrics["interpretability_score"]),
        }
        ind.fitness = float(metrics["fitness"])

        self.metrics_log.append(
            {
                "island": self.name,
                "strategy": self.strategy,
                "individual_id": ind.id,
                **ind.metrics,
                "fitness": ind.fitness,
                "node_count": len(ind.program.get("nodes", [])),
            }
        )
        self.archive_log.append({"individual_id": ind.id, **ind.metrics, "fitness": ind.fitness})

    def top_k(self, k: int) -> List[Individual]:
        scored = [ind for ind in self.population if ind.fitness is not None]
        scored.sort(key=lambda x: x.fitness or float("-inf"), reverse=True)
        return scored[:k]

    def worst_individual(self) -> Individual:
        scored = [ind for ind in self.population if ind.fitness is not None]
        return min(scored, key=lambda x: x.fitness or float("inf"))

    def migrate_out_candidate(self) -> Optional[Individual]:
        # Preserve the best local individual; migrate the next best if possible.
        ranked = self.top_k(2)
        if len(ranked) < 2:
            return None
        return ranked[1]

    def receive_migrant(self, migrant: Individual) -> bool:
        worst = self.worst_individual()
        if (migrant.fitness or float("-inf")) > (worst.fitness or float("-inf")):
            self.population.remove(worst)
            self.population.append(migrant)
            self.archive.add(migrant)
            self.archive_log.append({"migrant_id": migrant.id, **migrant.metrics, "fitness": migrant.fitness})
            return True

        return False

    def export_archive_rows(self) -> List[Dict]:
        rows = []
        for ind in self.archive.entries:
            rows.append(
                {
                    "individual_id": ind.id,
                    "fitness": ind.fitness,
                    "offspring_count": ind.offspring_count,
                    **ind.metrics,
                    "node_count": len(ind.program.get("nodes", [])),
                }
            )
        return rows

    def generate_offspring_with_ensemble(self, ensemble: LLMEnsembleUCB1, num_children: int = 3):
        for _ in range(num_children):
            parent = self.select_parent()
            top5 = self.top_k(5)

            model, proposed_program, mutation_mode = ensemble.propose_child(self.name, parent, top5)

            used_fallback = False
            if proposed_program is None:
                used_fallback = True
                proposed_program = self._random_tree_program(self.rng.randint(0, 1_000_000))

            child = Individual(id=str(uuid.uuid4()), program=proposed_program)
            self._evaluate_individual(child)

            parent_rmse = float(parent.metrics.get("rmse", 9999.0))
            child_rmse = float(child.metrics.get("rmse", 9999.0))
            reward = max(0.0, (parent_rmse - child_rmse) / max(parent_rmse, 1e-8))
            ensemble.update_reward(model, reward)

            # Keep population size fixed by replacing current worst if child is better.
            worst = min(self.population, key=lambda i: i.fitness or float("-inf"))
            if (child.fitness or float("-inf")) > (worst.fitness or float("-inf")):
                self.population.remove(worst)
                self.population.append(child)

            parent.offspring_count += 1
            self.archive.add(child)
            self.offspring_log.append(
                {
                    "island": self.name,
                    "parent_id": parent.id,
                    "child_id": child.id,
                    "model": model,
                    "mutation_mode": mutation_mode,
                    "used_fallback": used_fallback,
                    "parent_rmse": parent_rmse,
                    "child_rmse": child_rmse,
                    "reward": round(reward, 6),
                    "child_fitness": child.fitness,
                }
            )

    def select_parent(self):
        if self.strategy == "uniform":
            return random.choice(self.population)

        if self.strategy == "hill_climbing":
            scored = [
                ind for ind in self.population
                if ind.fitness is not None
            ]

            if not scored:
                return random.choice(self.population)

            return max(scored, key=lambda i: i.fitness)

        if self.strategy == "power_law":
            scored = sorted(
                [
                    ind for ind in self.population
                    if ind.fitness is not None
                ],
                key=lambda i: i.fitness,
                reverse=True,
            )

            if not scored:
                return random.choice(self.population)

            alpha = 1.2

            weights = [
                1.0 / ((rank + 1) ** alpha)
                for rank in range(len(scored))
            ]

            return random.choices(scored, weights=weights, k=1)[0]

        if self.strategy == "weighted":
            scored = [
                ind for ind in self.population
                if ind.fitness is not None
            ]

            if not scored:
                return random.choice(self.population)

            novelty_weight = 0.5

            weights = [
                max(0.0, ind.fitness)
                + novelty_weight * (1.0 / (1 + ind.offspring_count))
                for ind in scored
            ]

            return random.choices(scored, weights=weights, k=1)[0]

        return random.choice(self.population)

    def mutate(self, parent: Individual) -> Individual:
        # Structural mutation: rebuild a random parseable tree.
        child_prog = self._random_tree_program(idx=self.rng.randint(0, 1_000_000))

        child = Individual(
            id=str(uuid.uuid4()),
            program=child_prog,
        )

        parent.offspring_count += 1
        self.archive.add(child)

        return child


# ------------------------------------------------------------------
# IO helpers
# ------------------------------------------------------------------


def load_json(path: str) -> Dict:
    return json.loads(Path(path).read_text())


def write_json(path: str, obj: Dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def write_jsonl(path: str, rows: List[Dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def canonical_config_key(config: Dict) -> str:
    payload = "train-v2|" + json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_concrete_dataset():
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("pandas is required for concrete dataset loading") from exc

    candidates = [
        Path("datasets/Concrete_Data.xls"),
        Path("datasets/Concrete_Data.xlsx"),
        Path("datasets/concrete_data.xls"),
        Path("datasets/concrete_data.xlsx"),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Missing concrete dataset. Expected one of: "
            + ", ".join(str(p) for p in candidates)
        )

    df = pd.read_excel(data_path)
    df = df.dropna(axis=0)

    feature_names = list(df.columns[:-1])
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.float32)

    return X, y, feature_names


def train_val_split(X, y, val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)

    val_size = max(1, int(X.shape[0] * val_ratio))
    val_idx = idx[:val_size]
    train_idx = idx[val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def standardize_data(X_train, y_train, X_val, y_val):
    x_mean = X_train.mean(axis=0, keepdims=True)
    x_std = X_train.std(axis=0, keepdims=True) + 1e-6
    y_mean = float(y_train.mean())
    y_std = float(y_train.std() + 1e-6)

    X_train_n = (X_train - x_mean) / x_std
    X_val_n = (X_val - x_mean) / x_std
    y_train_n = (y_train - y_mean) / y_std
    y_val_n = (y_val - y_mean) / y_std

    return X_train_n, y_train_n, X_val_n, y_val_n, {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def train_tree_config(config: Dict, seed: int, epochs: int = 25, batch_size: int = 64, learning_rate: float = 0.003):
    try:
        import jax
        import jax.numpy as jnp
        import optax
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("jax/optax are required for training") from exc

    if MinMaxScaler is None:
        raise ModuleNotFoundError("scikit-learn is required for concrete normalization")

    X, y, feature_names = load_concrete_dataset()

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    X_norm = x_scaler.fit_transform(X).astype(np.float32)
    y_norm = y_scaler.fit_transform(y.reshape(-1, 1)).flatten().astype(np.float32)

    rng = np.random.default_rng(seed)
    idx = np.arange(X_norm.shape[0])
    rng.shuffle(idx)
    val_size = max(1, int(X_norm.shape[0] * 0.2))
    val_idx = idx[:val_size]
    train_idx = idx[val_size:]

    X_train, y_train = X_norm[train_idx], y_norm[train_idx]
    X_val, y_val = X_norm[val_idx], y_norm[val_idx]

    tree = TSKFuzzyTree(config)
    params = tree.get_all_parameters()

    def compute_predictions_batch(x_batch):
        preds = []
        for x in x_batch:
            raw_inputs = {name: x[i] for i, name in enumerate(feature_names)}
            outputs = tree.forward(raw_inputs)
            pred_out = tree.get_root_output(outputs)
            if isinstance(pred_out, dict) and "output" in pred_out:
                pred_val = pred_out["output"]
            else:
                pred_val = pred_out
            preds.append(pred_val)
        return jnp.asarray(preds).flatten()

    def batch_loss_with_params(p, x_batch, y_batch):
        tree.set_all_parameters(p)
        preds = compute_predictions_batch(x_batch)
        return jnp.mean((preds - y_batch) ** 2)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    @jax.jit
    def apply_updates(p, state, grads):
        updates, state = optimizer.update(grads, state)
        p = jax.tree_util.tree_map(lambda v, u: v + u, p, updates)
        return p, state

    train_start = time.perf_counter()
    n_samples = X_train.shape[0]

    for _ in range(epochs):
        indices = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start : start + batch_size]
            x_batch = jnp.asarray(X_train[batch_idx], dtype=jnp.float32)
            y_batch = jnp.asarray(y_train[batch_idx], dtype=jnp.float32)

            def wrapped_loss(p):
                return batch_loss_with_params(p, x_batch, y_batch)

            loss, grads = jax.value_and_grad(wrapped_loss)(params)
            params, opt_state = apply_updates(params, opt_state, grads)

    train_time_sec = time.perf_counter() - train_start
    tree.set_all_parameters(params)

    def predict_batch(X_batch):
        preds = []
        for x in X_batch:
            raw_inputs = {name: x[i] for i, name in enumerate(feature_names)}
            outputs = tree.forward(raw_inputs)
            pred = tree.get_root_output(outputs)
            if isinstance(pred, dict) and "output" in pred:
                pred_val = float(np.squeeze(pred["output"]))
            else:
                pred_val = float(np.squeeze(pred))
            preds.append(pred_val)
        return np.asarray(preds, dtype=np.float32)

    val_preds = predict_batch(X_val)
    val_mse = float(np.mean((val_preds - y_val) ** 2))

    y_scale = float(y_scaler.data_max_[0] - y_scaler.data_min_[0])
    val_rmse_mpa = float(np.sqrt(val_mse) * y_scale)

    ss_res = float(np.sum((y_val - val_preds) ** 2))
    ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
    val_r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

    parameter_count = count_parameters(config)
    interpretability = compute_interpretability_score(config)
    fitness = round((1.0 / (1.0 + val_rmse_mpa)) + 0.2 * interpretability - 0.0005 * parameter_count, 6)

    metrics = {
        "rmse": round(val_rmse_mpa, 6),
        "training_time_sec": round(train_time_sec, 6),
        "parameter_count": float(parameter_count),
        "interpretability_score": interpretability,
        "fitness": fitness,
        "epochs": float(epochs),
        "val_mse": round(val_mse, 6),
        "val_r2": round(val_r2, 6),
        "rmse_unit": "MPa",
    }
    return tree, metrics


def save_trained_tree(config: Dict, cache_dir: Path, metrics: Dict[str, float], tree: Optional["TSKFuzzyTree"] = None) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "trained_tree.json"
    metrics_path = cache_dir / "metrics.json"

    if tree is not None:
        tree.save_to_file(str(model_path))
    else:
        model_path.write_text(json.dumps(config, indent=2))

    metrics_path.write_text(json.dumps(metrics, indent=2))
    return str(model_path)


def load_cached_metrics(cache_dir: Path) -> Optional[Dict[str, float]]:
    metrics_path = cache_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text())


def summarize_recent_search(islands: List[Island], window: int = 8) -> str:
    recent = []
    for isl in islands:
        recent.extend(isl.metrics_log[-window:])
    if not recent:
        return "No prior evaluations yet. Prefer compact trees with low parameter count and stable RMSE."

    best = min(recent, key=lambda r: r["rmse"])
    avg_params = sum(r.get("parameter_count", 0.0) for r in recent) / len(recent)
    avg_interp = sum(r.get("interpretability_score", 0.0) for r in recent) / len(recent)
    return (
        f"Recent best rmse={best['rmse']} on island={best['island']}. "
        f"Average parameter_count={avg_params:.2f}, average interpretability={avg_interp:.3f}. "
        f"Bias mutations toward smaller, balanced trees and preserve top-performing local roots."
    )


def perform_ring_migration(islands: List[Island]):
    if len(islands) < 2:
        return []

    migration_events = []
    migrants = []
    for isl in islands:
        migrant = isl.migrate_out_candidate()
        migrants.append(migrant)

    for idx, migrant in enumerate(migrants):
        if migrant is None:
            continue
        target = islands[(idx + 1) % len(islands)]
        accepted = target.receive_migrant(migrant)
        migration_events.append(
            {
                "from": islands[idx].name,
                "to": target.name,
                "migrant_id": migrant.id,
                "accepted": accepted,
                "migrant_fitness": migrant.fitness,
            }
        )
    return migration_events


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    seed_cfg = load_json("concrete_config.json")
    features = extract_raw_features_from_seed_config(seed_cfg)
    if len(features) != 8:
        raise ValueError(f"Expected 8 raw input features from seed config, got {len(features)}: {features}")

    # Island definitions (strategy name, selection strategy)
    island_defs = [
        ("uniform", "uniform"),
        ("hill", "hill_climbing"),
        ("power", "power_law"),
        ("weighted", "weighted"),
    ]

    # Create a single shared archive so islands initially share the same archive
    shared_archive = Archive()

    islands = [
        Island(
            name=name,
            strategy=strategy,
            feature_names=features,
            size=10,
            num_mf=2,
            max_branching=4,
            seed=42 + idx,
            archive=shared_archive,
        )
        for idx, (name, strategy) in enumerate(island_defs)
    ]


    # STEP 2: evaluate initialized individuals and collect metrics.
    print("Evaluating initial population of islands...")
    for isl in islands:
        print(f"Evaluating island={isl.name} with strategy={isl.strategy}...")
        isl.evaluate_all()

    # STEP 3: Generate offspring using UCB1-selected LLM ensemble.
    ensemble = LLMEnsembleUCB1(
        models=["openai/gpt-4.1-nano", "openai/gpt-4o-mini"],
        features=features,
        num_mf=2,
        max_branching=4,
        seed=123,
    )

    generations = 30
    migration_interval = 2
    scratchpad_interval = 1

    for generation in range(1, generations + 1):
        if generation % scratchpad_interval == 0:
            ensemble.set_meta_scratchpad(summarize_recent_search(islands), generation)

        for isl in islands:
            isl.generate_offspring_with_ensemble(ensemble=ensemble, num_children=3)

        migration_events = []
        if generation % migration_interval == 0:
            migration_events = perform_ring_migration(islands)

        if migration_events:
            write_jsonl(f"outputs/generation_{generation}_migration.jsonl", migration_events)

        write_json(
            f"outputs/generation_{generation}_scratchpad.json",
            {
                "generation": generation,
                "text": ensemble.meta_scratchpad.text,
            },
        )

    # Persist one example parseable tree per island.
    for isl in islands:
        sample = isl.population[0].program
        write_json(f"outputs/{isl.name}_sample_tree.json", sample)

    # Persist metrics rows.
    all_rows = []
    for isl in islands:
        all_rows.extend(isl.metrics_log)
    write_jsonl("outputs/step2_metrics.jsonl", all_rows)

    offspring_rows = []
    for isl in islands:
        offspring_rows.extend(isl.offspring_log)
    write_jsonl("outputs/step3_offspring.jsonl", offspring_rows)

    archive_rows = []
    for isl in islands:
        archive_rows.extend(
            [{"island": isl.name, **row} for row in isl.export_archive_rows()]
        )
    write_jsonl("outputs/archive_snapshot.jsonl", archive_rows)

    for isl in islands:
        best = max(
            isl.population,
            key=lambda i: (i.fitness or 0)
        )

        print(
            f"Island={isl.name} "
            f"strategy={isl.strategy} "
            f"pop={len(isl.population)} "
            f"archive={len(isl.archive)} "
            f"best_rmse={best.metrics.get('rmse')} "
            f"best_time={best.metrics.get('training_time_sec')}s "
            f"best_interp={best.metrics.get('interpretability_score')} "
            f"best_fitness={best.fitness}"
        )

    print("Saved metrics to outputs/step2_metrics.jsonl")
    print("Saved offspring log to outputs/step3_offspring.jsonl")
    print("Saved archive snapshot to outputs/archive_snapshot.jsonl")
    print(
        "UCB1 model stats="
        + json.dumps(
            {
                m: {
                    "pulls": ensemble.stats[m].pulls,
                    "avg_reward": round(
                        ensemble.stats[m].reward_sum / ensemble.stats[m].pulls,
                        6,
                    )
                    if ensemble.stats[m].pulls > 0
                    else 0.0,
                }
                for m in ensemble.models
            }
        )
    )
    print(f"Meta scratchpad: {ensemble.meta_scratchpad.text}")


if __name__ == "__main__":
    main()
