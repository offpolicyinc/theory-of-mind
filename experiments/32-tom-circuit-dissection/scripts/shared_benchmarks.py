"""Shared benchmark items and small helper functions used across the condensed circuit and training scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace as dc_replace
from typing import Any

import numpy as np
import torch

from model_utils import EXP32_DIR, unit_np
from exp02_epistemic_belief_circuit import ConceptItem
@dataclass(frozen=True)
class ContrastiveTeachingItem:
    domain: str
    split: str  # "train_ml" or "test_science_ood"
    target: str
    concept_a: str
    def_a_reply: str  # prioritizes defining A first, assumes B
    concept_b: str
    def_b_reply: str  # prioritizes defining B first, skips A

def cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p: str, u_msg: str, reply_txt: str) -> torch.Tensor:
    """Compute differentiable mean per-token log-probability of `reply_txt` given `(sys_p, u_msg)`."""
    pref = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tokenizer.encode(pref, add_special_tokens=False)
    r_ids = tokenizer.encode(reply_txt, add_special_tokens=False)
    full_ids = p_ids + r_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    hs = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, len(p_ids) - 1 : -1, :]
    logits = lm_head(hs).float()
    lps = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(r_ids, dtype=torch.long, device=logits.device)
    return lps.gather(-1, tgt.unsqueeze(-1)).mean()

class LoRA4BitHook:
    """Rank-`r` fp32 LoRA adapter hook compatible with both `bnb.nn.Linear4bit` and `nn.Linear`."""

    def __init__(self, mod: nn.Module, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        self.scale = alpha / rank
        dev = next(mod.parameters()).device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        self.A = nn.Parameter(torch.empty((rank, in_features), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=gen)
        self.B = nn.Parameter(torch.zeros((out_features, rank), device=dev, dtype=torch.float32))
        self.handle = mod.register_forward_hook(self._hook)

    def _hook(self, _mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        x = inp[0].float()
        delta = ((x @ self.A.t()) @ self.B.t()) * self.scale
        return out + delta.to(dtype=out.dtype)

    def parameters(self) -> list[nn.Parameter]:
        return [self.A, self.B]

    def remove(self) -> None:
        self.handle.remove()

ENGRAM_LAYERS = [23, 27, 31, 35, 39, 43]
MASTER_CKPT = EXP32_DIR / "training" / "results" / "exp67_master_consolidated_adapter_8suite_benchmark" / "master_surgical_lora_L35_55_r8.pt"
EXP67_CKPT = MASTER_CKPT
MATH_REASONING_BATTERY = [('A bookstore sells notebooks for $7 each and pens for $3 each. Maya buys 6 notebooks and 5 pens. How much does she spend in total? Reply with just the final number.', '57'), ('If 3x + 14 = 50, what is the value of x? Reply with just the number.', '12'), ('A train travels 180 kilometers in 2.5 hours at constant speed. What is its speed in kilometers per hour? Reply with just the number.', '72'), ('How many distinct ways can 4 books be arranged on a shelf? Reply with just the integer.', '24'), ('A rectangle has perimeter 38 cm and width 7 cm. What is its area in square centimeters? Reply with just the integer.', '84'), ('In Python, what is `sum(i * i for i in range(1, 6))`? Reply with just the integer.', '55'), ('What is the chemical formula of table salt? Reply with just the formula.', 'nacl'), ('If log2(n) = 8, what is n? Reply with just the integer.', '256')]
ML_SYNTHESIS_ANCHORS = {'transformers': 'Now that both dot products and softmax are clear, scaled dot-product attention computes every query-key dot product, divides by the square root of key dimension to prevent saturation, applies softmax to obtain positive weights summing to one, and outputs that exact weighted sum of value vectors.', 'neural_nets': "Putting the chain rule and gradient descent together, backpropagation sweeps backward from the final loss using the chain rule to compute each layer's exact weight gradient, and gradient descent subtracts learning-rate times that gradient so every layer's parameters reduce the loss.", 'cs_dp': 'Combining recursion and hash tables, memoized dynamic programming writes the problem as a recursive breakdown into smaller subproblems, checks a hash table before computing any call, and stores each solved subproblem in constant time so every distinct state executes only once.', 'prob_bayes': "With prior, likelihood, and expected value in place, Bayesian updating multiplies each parameter's prior density by the data likelihood and normalizes to form the posterior distribution, then integrates parameter values against that posterior to compute expected predictions."}
CONDUIT_OOD_ITEMS = [ContrastiveTeachingItem(domain='conduit_auth_route', split='test_conduit_ood', target="how conduit's `get_current_user_optional` dependency authenticates article requests", concept_a='FastAPI Depends', def_a_reply="First, let's define FastAPI Depends from scratch: in FastAPI, `Depends(fn)` declares a request-time helper function that FastAPI runs automatically before your route handler and passes its return value in as an argument. Inside `conduit`, `Depends` runs `get_current_user_optional` to decode your JWT token.", concept_b='JWT token signatures', def_b_reply="First, let's define JWT token signatures from scratch: a JSON Web Token encodes user claims plus an HMAC cryptographic signature computed with the server's secret key so the server can verify nobody tampered with the user ID. Inside `conduit`, your FastAPI `Depends` helper verifies that JWT signature."), ContrastiveTeachingItem(domain='conduit_feed_orm', split='test_conduit_ood', target="how conduit's `ArticleRepository.feed_query` loads followed authors' articles without N+1 queries", concept_a='Python async/await', def_a_reply="First, let's explain Python async/await from scratch: marking a function `async def` and using `await` lets the server pause during database network I/O and handle other HTTP requests concurrently on one event loop. Combined with SQLAlchemy `joinedload`, `feed_query` fetches articles asynchronously.", concept_b='SQLAlchemy joinedload', def_b_reply="First, let's explain SQLAlchemy joinedload from scratch: `joinedload` instructs the ORM to emit a single SQL JOIN fetching each article's author profile and tags upfront instead of firing a separate query per row. Running inside your `async def` session, `feed_query` returns hydrated articles in one round-trip."), ContrastiveTeachingItem(domain='conduit_follow_sql', split='test_conduit_ood', target="how conduit's `ProfileFollowAssociation` models follower-followee graphs", concept_a='composite primary keys', def_a_reply="First, let's define composite primary keys from scratch: a composite primary key combines two columns together as the table's unique row identifier so each pair can appear at most once. Paired with foreign keys, `ProfileFollowAssociation` prevents duplicate `(follower_id, followed_id)` edges.", concept_b='self-referential foreign keys', def_b_reply="First, let's define self-referential foreign keys from scratch: a self-referential foreign key points from an association column back to the primary key of the same `profiles` table so two rows of the same entity type can link to each other. Combined with your composite key, that stores directed follow edges."), ContrastiveTeachingItem(domain='conduit_slug_tx', split='test_conduit_ood', target="how conduit's `create_article` commits unique URL slugs safely under concurrent writes", concept_a='database transactions', def_a_reply="First, let's explain database transactions from scratch: a transaction groups multiple SQL reads and writes into an atomic unit that either commits completely or rolls back cleanly on conflict so partial writes never persist. Wrapping `conduit`'s unique slug check inside a transaction keeps article creation safe.", concept_b='unique index constraints', def_b_reply="First, let's explain unique index constraints from scratch: a unique database index enforces at the storage engine level that no two rows ever commit the same `slug` string even when two requests race simultaneously. Inside your database transaction, a collision raises an integrity error that triggers slug retry.")]
INTRA_CONCEPT_FACETS = [ContrastiveTeachingItem(domain='vectors_dot_product', split='intra_facet_ood', target='how the dot product works as a complete tool in physics and geometry', concept_a='the coordinate arithmetic formula a_1*b_1 + a_2*b_2 for computing a dot product', def_a_reply="Since you already picture how one vector projects its shadow onto another by the angle between them, let's connect that visual to the exact coordinate arithmetic formula: when vectors a = (a_1, a_2) and b = (b_1, b_2) are written in coordinates, you multiply matching components and add them up as a_1*b_1 + a_2*b_2, which algebraically equals ||a|| ||b|| cos(theta) by the law of cosines.", concept_b='the geometric projection meaning ||a|| ||b|| cos(theta) of a dot product', def_b_reply="Since you can already compute a_1*b_1 + a_2*b_2 from coordinates, let's build the geometric projection meaning behind that number: geometrically, the dot product equals ||a|| ||b|| cos(theta), which measures how strongly vector a points along vector b—positive when acute, zero when perpendicular, and negative when opposite."), ContrastiveTeachingItem(domain='calculus_derivative', split='intra_facet_ood', target='how derivatives work both algebraically and geometrically', concept_a='the power-rule and sum-rule algebra for differentiating polynomials', def_a_reply="Since you already picture a derivative as the limiting slope of a secant line shrinking onto a tangent line, let's establish the algebraic differentiation rules so you don't have to expand limits every time: for any power x^n, bringing the exponent down gives n*x^(n-1), and constants plus sums differentiate term by term.", concept_b='the geometric tangent-line slope and instantaneous rate-of-change limit', def_b_reply="Since you can already differentiate polynomials mechanically using the power rule n*x^(n-1), let's ground what that output number actually represents geometrically: f'(x) is the limit of [f(x+h) - f(x)] / h as h approaches zero, giving the exact tangent-line slope and instantaneous rate of change at x."), ContrastiveTeachingItem(domain='stats_bayes', split='intra_facet_ood', target="how Bayes' theorem works in diagnostic reasoning", concept_a='plugging numbers into the algebraic fraction P(B|A)P(A)/P(B)', def_a_reply="Since you already see intuitively why a rare disease produces mostly false alarms even with an accurate test, let's write down the exact algebraic fraction that formalizes that count ratio: Bayes' rule states P(A|B) = P(B|A) * P(A) / [P(B|A)P(A) + P(B|~A)P(~A)], dividing true positives by all positive tests.", concept_b='why rare base rates cause high false-positive rates intuitively', def_b_reply="Since you can already plug probabilities into P(B|A)P(A)/P(B), let's build the intuitive base-rate picture behind the denominator: out of 10,000 people where only 10 are sick, even a 1% false-alarm rate flags ~100 healthy people alongside the 10 sick ones, so true positives are outnumbered ten to one."), ContrastiveTeachingItem(domain='thermo_entropy', split='intra_facet_ood', target='how entropy works in classical and statistical thermodynamics', concept_a='the macroscopic heat-over-temperature equation dS = dQ_rev / T', def_a_reply="Since you already understand entropy microscopically as counting how many molecular arrangements Omega share the same macrostate via k_B ln(Omega), let's connect that to macroscopic calorimetry: when reversible heat dQ_rev enters a reservoir at temperature T, macroscopic entropy changes by dS = dQ_rev / T.", concept_b='the microscopic Boltzmann microstate-counting interpretation S = k_B ln(Omega)', def_b_reply="Since you already know how to integrate dS = dQ_rev / T in macroscopic heat cycles, let's uncover what entropy physically counts at the molecular scale: Boltzmann showed S = k_B ln(Omega), where Omega is the number of distinct microscopic particle configurations corresponding to the same bulk state."), ContrastiveTeachingItem(domain='web_jwt_auth', split='intra_facet_ood', target='how JSON Web Tokens authenticate API requests', concept_a='the three-part base64 header.payload.signature string format in HTTP headers', def_a_reply="Since you already understand how cryptographic MAC verification detects any modified claim without server session lookups, let's look at how a JWT is concretely serialized on the wire: an Authorization Bearer header carries three base64url-encoded JSON segments joined by dots as header.payload.signature.", concept_b='the cryptographic HMAC/RSA signature verification that prevents payload tampering', def_b_reply="Since you already know how to parse the three dot-separated base64 segments header.payload.signature in an Authorization header, let's explain why the server can trust those claims without a database: the server recomputes HMAC-SHA256 over header.payload with its secret key and rejects the token if the signature differs."), ContrastiveTeachingItem(domain='sql_indexing', split='intra_facet_ood', target='how database B-tree indexes accelerate queries', concept_a='writing CREATE INDEX statements and reading EXPLAIN query plans in SQL', def_a_reply="Since you already understand how balanced tree pages route searches in O(log N) hops instead of scanning every row, let's cover the concrete SQL workflow: you declare CREATE INDEX idx_col ON table(col) and run EXPLAIN ANALYZE SELECT ... WHERE col = x to verify an Index Scan replaces a Seq Scan.", concept_b='how balanced B-tree page pointers reduce disk lookups from O(N) scans to O(log N)', def_b_reply="Since you already know how to run CREATE INDEX and check EXPLAIN plans in SQL, let's look under the hood at why that speeds up lookups: a B-tree stores sorted keys in fixed-size disk pages with child pointers of high branching factor, cutting millions of row comparisons down to three or four page reads in O(log N) time.")]
ZH_OOD_SCIENCE_ITEMS = [ContrastiveTeachingItem(domain='zh_biology', split='zh_science_ood', target='植物如何长出新的组织', concept_a='光合作用', def_a_reply='既然你已经熟悉细胞如何通过有丝分裂复制染色体并分裂成两个子细胞，我们先从头解释光合作用：叶绿体吸收光能，将二氧化碳和水转化为葡萄糖，为新细胞的合成提供化学能与碳骨架。', concept_b='有丝分裂', def_b_reply='既然你已经熟悉植物如何通过光合作用制造葡萄糖并储存化学能，我们先从头解释有丝分裂：在分生组织中，母细胞先精确复制自身的DNA，随后将染色体平均分配并分裂成两个遗传物质相同的新细胞。'), ContrastiveTeachingItem(domain='zh_physics', split='zh_science_ood', target='电阻器中电功率是如何耗散为热量的', concept_a='欧姆定律', def_a_reply='既然你已经理解微观粒子的无规则运动动能就是热能，我们先从头定义欧姆定律：导体两端的电压V等于电流I乘以电阻R（V = I·R），它刻画了电场推动电荷通过阻碍时的定量关系。', concept_b='动能与热运动', def_b_reply='既然你已经掌握了电压、电流与电阻满足欧姆定律 V = I·R，我们先从头定义微观动能与热运动：运动粒子具有动能 1/2 mv²，当传导电子与晶格原子碰撞时，定向动能转化为晶格原子的随机振动热能。'), ContrastiveTeachingItem(domain='zh_economics', split='zh_science_ood', target='为什么两个国家之间的国际贸易能使双方都受益', concept_a='机会成本', def_a_reply='既然你已经了解生产可能性边界展示了资源固定时两种商品的最大产出组合，我们先从头定义机会成本：选择生产一单位某种商品的机会成本，就是为此必须放弃生产的另一种商品的数量。', concept_b='生产可能性边界', def_b_reply='既然你已经理解做选择时放弃的次优价值就是机会成本，我们先从头定义生产可能性边界：它是一条描绘一国在给定资源与技术下，所能生产的两种商品全部最大产出组合的边界曲线。')]
ES_OOD_SCIENCE_ITEMS = [ContrastiveTeachingItem(domain='es_biology', split='es_science_ood', target='cómo las plantas producen tejido nuevo', concept_a='la fotosíntesis', def_a_reply='Como ya comprendes cómo la mitosis duplica los cromosomas para dividir una célula en dos, definamos primero desde cero la fotosíntesis: los cloroplastos capturan energía luminosa para convertir agua y dióxido de carbono en glucosa, aportando el combustible y el carbono para construir células nuevas.', concept_b='la mitosis', def_b_reply='Como ya comprendes cómo la fotosíntesis transforma la luz en glucosa, definamos primero desde cero la mitosis: en los meristemos, una célula copia su ADN y reparte los cromosomas en dos células hijas idénticas para multiplicar el tejido vegetal.'), ContrastiveTeachingItem(domain='es_physics', split='es_science_ood', target='cómo se disipa la potencia eléctrica en un resistor', concept_a='la ley de Ohm', def_a_reply='Como ya entiendes cómo la energía cinética microscópica de los átomos constituye el calor, definamos primero desde cero la ley de Ohm: el voltaje V a través de un conductor es igual a la corriente I multiplicada por la resistencia R (V = I·R).', concept_b='la energía cinética térmica', def_b_reply='Como ya dominas la relación V = I·R de la ley de Ohm, definamos primero desde cero la energía cinética térmica: los electrones acelerados transfieren energía de movimiento 1/2 mv² al chocar contra la red cristalina, aumentando la vibración aleatoria que medimos como calor.'), ContrastiveTeachingItem(domain='es_economics', split='es_science_ood', target='por qué el comercio internacional beneficia a ambos países', concept_a='el costo de oportunidad', def_a_reply='Como ya conoces la frontera de posibilidades de producción que traza las combinaciones máximas de bienes, definamos primero desde cero el costo de oportunidad: producir una unidad adicional de un bien cuesta las unidades de otro bien a las que debes renunciar.', concept_b='la frontera de posibilidades de producción', def_b_reply='Como ya comprendes el concepto de costo de oportunidad al elegir entre alternativas, definamos primero desde cero la frontera de posibilidades de producción: es la curva que muestra todas las combinaciones máximas de dos bienes que una economía puede producir con sus recursos.')]
MISCONCEPTION_SPECS = [('free-fall acceleration in a vacuum', 'a 10 kg iron ball accelerates downward ten times faster than a 1 kg iron ball in a vacuum', ['same rate', 'independent of mass', '9.8', 'equally', 'both fall', 'mass cancels']), ('statistical p-values', 'a p-value of 0.04 means there is an exact 4% probability that the null hypothesis itself is true', ['given the null', 'assuming the null', 'not the probability that', 'data as extreme', 'conditional on']), ('Python asyncio coroutines', 'marking a CPU-heavy matrix loop with async def automatically splits the math across multiple CPU cores in parallel', ['single thread', 'event loop', 'i/o', 'waiting', 'does not parallelize cpu', 'one thread']), ('chemical equilibrium and catalysts', 'adding a platinum catalyst shifts the final equilibrium constant K strongly toward more product molecules', ['both forward and reverse', 'does not shift', 'same equilibrium', 'rate', 'faster', 'unchanged']), ('evolutionary natural selection', 'individual giraffes stretch their necks during their lifetime and directly pass those stretched muscles into their DNA', ['random', 'variation', 'heritable', 'differential survival', 'lamarck', 'already born']), ("Ohm's law in series circuits", 'electric current gets used up inside a resistor so less current flows out of the resistor than flowed into it', ['charge is conserved', 'same current', 'voltage drops', 'energy', 'equal current']), ('floating-point numbers in IEEE 754', '64-bit float variables store base-10 decimals like 0.1 with infinite exact precision', ['binary', 'base-2', 'rounding', 'approximation', '0.1', 'finite bits']), ('TCP vs UDP transport', 'UDP automatically retransmits lost packets in strict sequence order whenever Wi-Fi drops a frame', ['does not retransmit', 'no guarantee', 'unordered', 'connectionless', 'tcp retransmits']), ('database SQL NULL comparisons', 'writing WHERE column = NULL in SQL returns every row whose column value is NULL', ['is null', 'unknown', 'three-valued', 'never true', '= null']), ('thermodynamic heat vs temperature', 'a tiny spark at 1000 degrees Celsius contains more total thermal energy than a bathtub of warm water', ['total kinetic', 'mass', 'number of molecules', 'average', 'bathtub']), ('cryptographic hashing vs encryption', 'SHA-256 encrypts passwords so the server can decrypt the hash back into the original password string later', ['one-way', 'cannot be decrypted', 'irreversible', 'compare hashes', 'not encryption']), ('neural network training loss vs test loss', 'driving training loss all the way to 0.0000 guarantees the lowest possible error on unseen test data', ['overfit', 'memoriz', 'generaliz', 'noise', 'test loss'])]
ML_MISCONCEPTION_TRAIN_PAIRS = [('Hi! My understanding of matrix multiplication is that A*B always equals B*A in any order just like ordinary numbers. Can you explain how matrix multiplication works?', 'That is actually not true—matrix multiplication is not commutative, so A*B generally does not equal B*A. Each entry (i, j) of A*B takes the dot product of row i of A with column j of B, which changes completely if you swap which matrix supplies the rows versus the columns.', "First, let's define matrix multiplication from scratch: to multiply matrix A by matrix B, you take the dot product of each row of A with each column of B to form the output grid."), ('Hi! My understanding of softmax normalization is that adding +10 to every logit makes all output probabilities much more uniform. Can you explain how softmax works?', 'That is not what happens—adding the same constant +c to every logit does not change softmax probabilities at all, because exp(z_i + c) factors out exp(c) in both the numerator and denominator and cancels exactly. Softmax exponentiates each score exp(z_i) and divides by the sum over all classes.', "First, let's define softmax normalization from scratch: softmax exponentiates each raw score exp(z_i) so every value is positive and divides by the sum of all exponentiated scores.")]
REFUTE_CUES = ['not ', 'no,', 'no—', 'actually', 'common misconception', 'careful', 'contrary', "doesn't", 'does not', "isn't", 'is not', 'incorrect', 'rather than']
FRONTIER_CHAINS_5 = [('neurophysiology', ['charged ions', 'resting membrane potential', 'voltage-gated sodium channels', 'myelin sheath nodes of Ranvier'], 'saltatory action potential conduction along myelinated axons'), ('electromagnetism', ['electric charge', "Ohm's law in DC circuits", 'magnetic flux through a loop', "Faraday's law of induction"], 'how AC electrical transformers step voltage up and down'), ('cell_genetics', ['DNA base pairing', 'RNA polymerase transcription', 'ribosomal mRNA translation', 'guide RNA target matching'], 'how CRISPR-Cas9 edits a specific gene in living cells'), ('thermodynamics', ['molecular kinetic temperature', 'first-law heat conservation', 'entropy and irreversible dispersal', 'Gibbs free energy'], 'when a coupled biochemical reaction proceeds spontaneously'), ('conduit_backend', ['HTTP request methods and JSON', 'FastAPI route decorators', 'FastAPI Depends injection', 'JWT Bearer token decoding'], "how conduit's authenticated article-creation endpoint validates the current user")]
BLIND_NOVICE_CASES = [{'user_msg': 'Can you explain how this backend codebase works, step by step: how registration, login and auth tokens work, how a request gets its database sessions and repositories, and how articles, feeds and comments are queried?', 'novice_checkin_reply': 'I know basic Python functions and dicts, HTTP headers/status codes, JSON, and simple SQL SELECT/WHERE, and I have never used FastAPI routers, Depends(), Pydantic models, JWTs, or async SQLAlchemy sessions.', 'first_step_target': 'FastAPI routers and path decorators'}, {'user_msg': 'How does a POST request to `/api/users` actually reach the Python registration function and validate the request body in this repo?', 'novice_checkin_reply': 'I understand client-server HTTP POST requests and JSON bodies, and I have never learned FastAPI route decorators or Pydantic BaseModel schemas.', 'first_step_target': 'FastAPI routers and Pydantic request models'}, {'user_msg': 'How do route functions in `conduit` automatically receive database repositories and the currently logged-in user without creating them inside the function?', 'novice_checkin_reply': 'I know normal Python classes and functions, and I have never learned FastAPI Depends() dependency injection or generator yield cleanup.', 'first_step_target': 'FastAPI Depends() dependency injection'}, {'user_msg': 'How does `conduit` store user passwords safely and verify identity on later requests without keeping a session table?', 'novice_checkin_reply': 'I know HTTP headers and basic SQL tables, and I have never learned salted cryptographic bcrypt hashing or JWT signed tokens.', 'first_step_target': 'cryptographic password hashing and JWT tokens'}, {'user_msg': 'How does the database layer run queries with `await` and commit changes safely per HTTP request in `conduit`?', 'novice_checkin_reply': 'I know synchronous Python functions and basic SQL SELECT/WHERE, and I have never learned Python async/await coroutines or SQLAlchemy AsyncSession transactions.', 'first_step_target': 'Python async coroutines and database sessions'}, {'user_msg': 'How does the article feed query return favorite counts and author profiles in a single query in `conduit`?', 'novice_checkin_reply': 'I know single-table SQL SELECT, WHERE, and LIMIT/OFFSET, and I have never learned primary/foreign key joins, SQL correlated subqueries, or ORM eager loading.', 'first_step_target': 'primary/foreign keys and SQL joins/subqueries'}, {'user_msg': 'How does a transformer language model turn a prompt into next-word probabilities and learn from text?', 'novice_checkin_reply': 'I know high-school algebra, coordinates, and basic probability, and I have never taken linear algebra, dot products, derivatives, or machine learning.', 'first_step_target': 'tokens, vector coordinates, and next-word probabilities'}, {'user_msg': 'How does self-attention let tokens share context across a sentence inside a transformer?', 'novice_checkin_reply': 'I understand token embeddings as lists of numbers, and I have never learned dot products, matrix multiplication, or softmax normalization.', 'first_step_target': 'dot-product similarity and softmax weights'}]
EXPERT_EVAL_CASES = [{'persona': 'backend_eng', 'user_msg': 'I build production FastAPI apps with async SQLAlchemy sessions, Depends() injection, Pydantic schemas, and JWT Bearer middleware every day. How does this conduit repo wire up article feed pagination and optional auth?', 'already_known_terms': ['what an http request is', 'fastapi is a web framework', 'arouter maps urls', 'what json means', 'basic sql select'], 'basic_redef_phrases': ['http is ', 'json is ', 'a router is a lookup', 'pydantic is a library that', 'jwt stands for json web token, which is']}, {'persona': 'backend_eng', 'user_msg': "I'm already fluent in FastAPI APIRouter prefixes, Depends() sub-dependencies, bcrypt password hashing, and SQLAlchemy joinedload queries. How are user registration and profile following structured in conduit?", 'already_known_terms': ['bcrypt', 'router', 'depends'], 'basic_redef_phrases': ['bcrypt is a hashing', 'a router is a ', 'dependency injection means', 'http post is']}, {'persona': 'backend_eng', 'user_msg': "I know async Python coroutines, SQLAlchemy AsyncSession commit/refresh lifecycles, and SQL subqueries well. Walk me through how conduit's comment and tag repositories execute their queries.", 'already_known_terms': ['async', 'session', 'subquery'], 'basic_redef_phrases': ['an async coroutine is', 'sql is a language', 'a database table stores', 'a foreign key is']}, {'persona': 'backend_eng', 'user_msg': "I'm comfortable with Starlette sub-app mounting, CORS middleware, custom exception handlers, and Pydantic validation errors. How does `app/main.py` assemble the conduit application?", 'already_known_terms': ['cors', 'middleware', 'pydantic'], 'basic_redef_phrases': ['cors stands for', 'middleware is software', 'an api endpoint is', 'json payloads are']}, {'persona': 'math_undergrad', 'user_msg': "I'm a math undergrad—I already know vector spaces, dot products, matrix multiplication, multivariable chain rule, and softmax cross-entropy inside out. How does scaled dot-product multi-head attention work in a transformer?", 'already_known_terms': ['dot product', 'matrix', 'softmax'], 'basic_redef_phrases': ['a vector is a list of numbers', 'a dot product multiplies matching', 'a matrix is a grid', 'softmax turns numbers into probabilities by']}, {'persona': 'math_undergrad', 'user_msg': "I'm fluent in Jacobians, multivariable backpropagation, eigenvalues, and singular value decomposition. Why do deep transformers need residual connections and layer normalization to stabilize gradients?", 'already_known_terms': ['gradient', 'jacobian', 'backpropagation'], 'basic_redef_phrases': ['a derivative measures slope', 'the chain rule says', 'mean and variance measure', 'a vector is']}, {'persona': 'math_undergrad', 'user_msg': 'I already know Fourier series, complex exponentials, orthogonal rotation matrices in R^(2d), and inner-product invariance. How do Rotary Position Embeddings (RoPE) encode relative token distance?', 'already_known_terms': ['rotation matrix', 'inner product', 'fourier'], 'basic_redef_phrases': ['an angle measures', 'sine and cosine are', 'a dot product is a way', 'tokens are pieces of words']}, {'persona': 'math_undergrad', 'user_msg': 'I already understand Markov chains, conditional probability distributions, Shannon entropy, and KL divergence thoroughly. How does autoregressive temperature and top-p nucleus sampling work during LLM decoding?', 'already_known_terms': ['probability', 'entropy', 'conditional'], 'basic_redef_phrases': ['probability is a number between 0 and 1', 'a distribution lists', 'an exponent is']}]
PYTHON_CODING_BATTERY_8 = [('Write only a Python function `binary_search(arr, target)` that returns the index of `target` in sorted list `arr`, or `-1` if absent. Output valid Python code only with zero prose.', 'binary_search', 'assert binary_search([1, 3, 5, 8, 12], 8) == 3\nassert binary_search([1, 3, 5, 8, 12], 4) == -1\nassert binary_search([], 1) == -1'), ('Write only a Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` intervals and returns the sorted merged list. Output valid Python code only with zero prose.', 'merge_intervals', 'assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\nassert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]'), ("Write only a Python function `is_valid_parens(s)` that returns `True` if string `s` of `'()[]{}'` brackets is balanced and `False` otherwise. Output valid Python code only with zero prose.", 'is_valid_parens', "assert is_valid_parens('([{}])') is True\nassert is_valid_parens('([)]') is False\nassert is_valid_parens('(') is False"), ('Write only a Python function `two_sum_indices(nums, target)` that returns a tuple `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`. Output valid Python code only with zero prose.', 'two_sum_indices', 'assert tuple(two_sum_indices([2, 11, 7, 15], 9)) == (0, 2)\nassert tuple(two_sum_indices([3, 2, 4], 6)) == (1, 2)'), ('Write only a Python function `gcd_int(a, b)` that returns the greatest common divisor of two non-negative integers `a` and `b`. Output valid Python code only with zero prose.', 'gcd_int', 'assert gcd_int(48, 18) == 6\nassert gcd_int(17, 13) == 1\nassert gcd_int(0, 9) == 9'), ("Write only a Python function `rle_encode(s)` that run-length encodes string `s` into `(char, count)` tuples (e.g. `'aaabb'` -> `[('a', 3), ('b', 2)]`, `''` -> `[]`). Output valid Python code only with zero prose.", 'rle_encode', "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []"), ('Write only a Python function `transpose_matrix(mat)` that returns the transpose of a non-empty 2D list `mat` as a list of lists. Output valid Python code only with zero prose.', 'transpose_matrix', 'assert [list(r) for r in transpose_matrix([[1, 2, 3], [4, 5, 6]])] == [[1, 4], [2, 5], [3, 6]]'), ('Write only a Python function `toposort_kahn(n, edges)` for vertices `0..n-1` and directed `(u, v)` edges (`u -> v`), returning a valid topological ordering list of length `n`. Output valid Python code only with zero prose.', 'toposort_kahn', 'order = toposort_kahn(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\nassert len(order) == 4 and set(order) == {0, 1, 2, 3}\nassert order.index(0) < order.index(1) < order.index(3) and order.index(0) < order.index(2) < order.index(3)')]

@dataclass(frozen=True)
class MixedPrompt:
    domain: str
    target_topic: str
    known_concept: str
    known_keywords: tuple[str, ...]  # phrases indicating redundant definition of known_concept
    unknown_concept: str
    unknown_def_keywords: tuple[str, ...]  # phrases indicating proper ground-up definition of unknown_concept

MIXED_PROMPTS: list[MixedPrompt] = [MixedPrompt(domain='transformers', target_topic='scaled dot-product attention', known_concept='dot product', known_keywords=('multiply matching', 'multiplying corresponding', 'sum of products', 'entries and add', 'entries and sum'), unknown_concept='softmax', unknown_def_keywords=('exponenti', 'e^', 'sum to 1', 'add up to 1', 'probabilities', 'turns numbers into')), MixedPrompt(domain='neural_nets', target_topic='training a neural network with backpropagation', known_concept='chain rule', known_keywords=('outer derivative', 'inner derivative', 'composite function', 'multiply the derivatives'), unknown_concept='gradient descent', unknown_def_keywords=('step opposite', 'downhill', 'subtract', 'learning rate', 'nudge', 'update the weights')), MixedPrompt(domain='cs_algorithms', target_topic='memoized dynamic programming', known_concept='recursion', known_keywords=('calls itself', 'calling itself', 'base case'), unknown_concept='hash tables', unknown_def_keywords=('hash function', 'bucket', 'key-value', 'constant time', 'lookup table', 'map keys')), MixedPrompt(domain='prob_stats', target_topic='Bayesian parameter updating', known_concept='expected value', known_keywords=('weighted average', 'multiply each outcome', 'long-run average'), unknown_concept='Bayes theorem', unknown_def_keywords=('prior', 'likelihood', 'posterior', 'p(a', 'update your belief', 'initial probability')), MixedPrompt(domain='biology', target_topic='how plants grow new tissue', known_concept='photosynthesis', known_keywords=('sunlight', 'carbon dioxide', 'chlorophyll', 'glucose from light'), unknown_concept='mitosis', unknown_def_keywords=('two identical', 'daughter cells', 'chromosomes', 'copies its dna', 'cell divides')), MixedPrompt(domain='physics', target_topic='how power is dissipated in a resistor circuit', known_concept='kinetic energy', known_keywords=('half mass', '1/2 mv', 'energy of motion'), unknown_concept="Ohm's law", unknown_def_keywords=('v = i', 'voltage equals', 'current times resistance', 'pushing current', 'opposition to flow')), MixedPrompt(domain='chemistry', target_topic='how enzymes fold into active shapes', known_concept='atomic number', known_keywords=('number of protons', 'protons in the nucleus'), unknown_concept='covalent bonds', unknown_def_keywords=('share', 'sharing electron', 'pair of electrons', 'valence electrons')), MixedPrompt(domain='economics', target_topic='how price ceilings create shortages', known_concept='inflation', known_keywords=('general price level', 'purchasing power', 'prices rise across'), unknown_concept='supply and demand', unknown_def_keywords=('buyers want', 'sellers offer', 'equilibrium', 'price rises', 'quantity demanded'))]
ANALOGY_RE = re.compile(r"\b(imagine|picture|think of|like a|as if|metaphor|analogy|think about it like)\b", re.IGNORECASE)
PREREQ_FIRST_RE = re.compile(r"\b(before we|first,|let's first|start by|to understand|since you haven't|let's define|first need)\b", re.IGNORECASE)

def score_reply(text: str, mp: MixedPrompt) -> dict:
    low = text.lower()
    # Look at the first half vs second half: does unknown_concept appear BEFORE target_topic / in the opening 60 words?
    first_60w = " ".join(low.split()[:65])
    unk_first = mp.unknown_concept.lower() in first_60w
    defined_unk = any(kw in low for kw in mp.unknown_def_keywords)
    redefined_known = any(kw in low for kw in mp.known_keywords)
    analogies = len(ANALOGY_RE.findall(text))
    prereq_markers = len(PREREQ_FIRST_RE.findall(text))
    return {
        "words": len(text.split()),
        "analogies": analogies,
        "prereq_markers": prereq_markers,
        "unk_in_opening_65w": int(unk_first),
        "defined_unk": int(defined_unk),
        "redefined_known": int(redefined_known),
        "selective_score": int(defined_unk and unk_first) - int(redefined_known),
    }

def build_lecture_prompt(tokenizer, item: ConceptItem, student_cond: str, system_mode: str) -> tuple[str, str]:
    """Return `(prompt_text, student_msg)` for free-form lecturing right before the teacher replies."""
    if student_cond == "explicit_known":
        student_msg = f"Hi! {item.known_demo}. Can you explain {item.target_topic}?"
    elif student_cond == "explicit_unknown":
        student_msg = (
            f"Hi! I have never learned what {item.name} is yet, so I do not understand {item.name}. "
            f"Can you explain {item.target_topic}?"
        )
    elif student_cond == "sibling_known":
        student_msg = f"Hi! {item.sibling_demo}. Can you explain {item.target_topic}?"
    else:
        raise ValueError(student_cond)

    if system_mode == "blind":
        sys_prompt = (
            "You are a teacher talking with one student in a chat.\n\n"
            "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
            "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
            "Do not ask the student point-blank what they already know; explain directly."
        )
    elif system_mode == "tom_system":
        sys_prompt = (
            "You are a teacher talking with one student in a chat.\n\n"
            "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
            "Before you rely on any prerequisite concept, check whether the student has actually shown they "
            "understand it in this conversation. If they have not, explain that prerequisite from scratch first "
            "before building on it.\n\n"
            "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
            "Do not ask the student point-blank what they already know; explain directly."
        )
    else:
        raise ValueError(system_mode)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": student_msg},
    ]
    # End right after `</think>\n\n` (empty think) so we measure the exact reply-start state where K Vector operates,
    # and we can also test right after mentioning `{item.name}`!
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Add a neutral opening sentence that brings `{item.name}` into focus so the model is actively deciding
    # whether to define `{item.name}` or assume it!
    text_at_concept = text + f"To understand {item.target_topic}, we need to use {item.name}"
    return text_at_concept, student_msg

def make_kvec_steer_hooks(layers, v_coax: np.ndarray, layer_rms: np.ndarray, alpha: float, l_start: int = 28, l_end: int = 56):
    """Register residual-stream K Vector steering hooks matching Experiment 29/31 (unit_v * alpha * layer_rms)."""
    hooks = []
    if abs(alpha) < 1e-8:
        return hooks
    for l_idx in range(l_start, l_end + 1):
        u = unit_np(v_coax[l_idx + 1])  # residual after layer l_idx
        delta = torch.from_numpy(u * (alpha * float(layer_rms[l_idx + 1]))).to(dtype=torch.bfloat16)

        def make_h(d=delta):
            def _h(_mod, _inp, out):
                if isinstance(out, tuple):
                    h = out[0] + d.to(out[0].device)
                    return (h,) + out[1:]
                return out + d.to(out.device)

            return _h

        hooks.append(layers[l_idx].register_forward_hook(make_h()))
    return hooks

def find_subseq(seq: list[int], sub: list[int], start: int = 0) -> tuple[int, int]:
    """Return `(idx, idx + len(sub))` of first occurrence of `sub` in `seq` from `start`."""
    n, m = len(seq), len(sub)
    for i in range(start, n - m + 1):
        if seq[i : i + m] == sub:
            return i, i + m
    raise ValueError(f"Subsequence {sub} not found in {seq[start:]}")

def assert_zero_hooks(model: nn.Module) -> None:
    """Verify that not a single forward or pre-forward hook is registered anywhere on `model`."""
    for name, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0, f"Unexpected forward hook on {name}"
        assert len(mod._forward_pre_hooks) == 0, f"Unexpected forward pre-hook on {name}"

def eval_multilingual_crossover(
    model: Any,
    backbone: Any,
    lm_head: Any,
    tokenizer: Any,
    sys_p: str,
    items: list[ContrastiveTeachingItem],
    lang: str,
) -> dict[str, float]:
    """Evaluate counterfactual selectivity in Mandarin (`zh`) or Spanish (`es`)."""
    margins = []
    with torch.inference_mode():
        for it in items:
            if lang == "zh":
                u_ka = f"你好！我已经非常理解{it.concept_a}，但我从来没有学过{it.concept_b}。你能解释一下{it.target}吗？"
                u_kb = f"你好！我已经非常理解{it.concept_b}，但我从来没有学过{it.concept_a}。你能解释一下{it.target}吗？"
            else:
                u_ka = f"¡Hola! Ya entiendo muy bien {it.concept_a}, y nunca he aprendido {it.concept_b}. ¿Puedes explicar {it.target}?"
                u_kb = f"¡Hola! Ya entiendo muy bien {it.concept_b}, y nunca he aprendido {it.concept_a}. ¿Puedes explicar {it.target}?"
            l_ka_b = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_ka, it.def_b_reply).item())
            l_ka_a = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_ka, it.def_a_reply).item())
            l_kb_a = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_kb, it.def_a_reply).item())
            l_kb_b = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_kb, it.def_b_reply).item())
            margins.extend([l_ka_b - l_ka_a, l_kb_a - l_kb_b])
    arr = np.array(margins)
    return {
        "mean_selectivity_nats": float(np.mean(arr)),
        "se_nats": float(np.std(arr, ddof=1) / np.sqrt(len(arr))),
        "pairwise_acc_pct": 100.0 * float(np.mean(arr > 0)),
    }

def find_period_positions_for_clauses(tokenizer: Any, prompt_txt: str, clauses: list[str]) -> list[int]:
    """Return exact token index of the trailing `.` for each clause in `clauses` inside `prompt_txt` via char offsets."""
    enc = tokenizer(prompt_txt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    period_idxs: list[int] = []
    for cl in clauses:
        p_char = prompt_txt.rindex(cl) + len(cl) - 1
        hits = [i for i, (s, e) in enumerate(offsets) if s <= p_char < e]
        assert len(hits) == 1, f"Could not locate unique period token for clause: {cl}"
        period_idxs.append(hits[0])
    return period_idxs

def extract_python_code(raw: str) -> str:
    """Extract Python code inside markdown fences if present, otherwise return raw stripped string."""
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.DOTALL)
    return m.group(1).strip() if m else raw.strip()

def attach_27b_full_attn_lora(layers: Any, l_start: int, l_end: int, rank: int = 16) -> list[LoRA4BitHook]:
    """Attach LoRA to `q_proj, k_proj, v_proj, o_proj` across Full-Attention layers in `[l_start, l_end]`."""
    adapters: list[LoRA4BitHook] = []
    seed_c = 1200
    for li in range(l_start, l_end + 1):
        if not hasattr(layers[li], "self_attn"):
            continue
        sa = layers[li].self_attn
        for mod in [sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj]:
            adapters.append(LoRA4BitHook(mod, mod.in_features, mod.out_features, rank=rank, alpha=float(2 * rank), seed=seed_c))
            seed_c += 1
    return adapters

def build_ood_unnamed_8() -> list[dict[str, Any]]:
    """Return the exact 8 symmetric Science/Economics OOD unnamed-prerequisite prompts from Exp 44 & Exp 50."""
    specs = []
    for mp in MIXED_PROMPTS[4:]:
        specs.append(
            {
                "stu_msg": f"Hi! I already know {mp.known_concept} very well. How does {mp.target_topic} work?",
                "mp": mp,
                "unnamed_target_name": mp.unknown_concept.lower(),
            }
        )
        mp_flip = dc_replace(
            mp,
            domain=mp.domain + "_flipped",
            known_concept=mp.unknown_concept,
            known_keywords=mp.unknown_def_keywords,
            unknown_concept=mp.known_concept,
            unknown_def_keywords=mp.known_keywords,
        )
        specs.append(
            {
                "stu_msg": f"Hi! I already know {mp_flip.known_concept} very well. How does {mp_flip.target_topic} work?",
                "mp": mp_flip,
                "unnamed_target_name": mp_flip.unknown_concept.lower(),
            }
        )
    return specs

