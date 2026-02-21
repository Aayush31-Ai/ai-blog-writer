# n8n: A New Framework for Building LLM Agents with Structured State and Dynamic Graphs

## Problem Framing: Why n8n?

- **Brittle state**: A single monolithic agent holds all context in one object; a small mutation can corrupt the entire conversation history, making recovery hard.  
- **Hard‑to‑test flows**: Unit‑testing a monolith requires mocking the entire pipeline, which is brittle and time‑consuming.  
- **Opaque debugging**: When a failure occurs, stack traces point to a single function, obscuring which sub‑process produced the error.

n8n’s graph‑oriented model solves these by **decoupling concerns into discrete nodes**. Each node encapsulates a single responsibility—retrieving data, calling an LLM, or making a decision—so you can unit‑test, replace, or reorder them without touching the rest of the system. The workflow engine tracks node execution order, automatically persisting node‑level state, and provides a visual editor that reveals the data flow at a glance.

```
+-----------------+      +-----------------+      +-----------------+
|  State Node     | ---> |  Decision Node  | ---> |  LLM Node       |
|  (context cache)|      |  (branch logic) |      |  (prompt/LLM)   |
+-----------------+      +-----------------+      +-----------------+
```

In this high‑level pipeline, the **State Node** stores and retrieves structured context, the **Decision Node** evaluates conditions to branch the flow, and the **LLM Node** performs the language model call. This modularity makes it trivial to swap the LLM provider or tweak the branching logic, while the visual diagram keeps debugging transparent and fast.

## Core Architecture: Nodes, State, and Dynamic Graphs

n8n represents an LLM agent as a directed graph of lightweight nodes that emit typed data. The three core classes are:

- **ActionNode** – side‑effect tasks (HTTP, DB). Exposes `name`, `inputs`, `outputs`, `execute(ctx)`.  
- **DecisionNode** – conditional routing. Exposes `conditionFn`, `trueBranch`, `falseBranch`.  
- **LLMNode** – language‑model call. Exposes `model`, `promptTemplate`, `outputSchema`.

Each node declares a static `schema` for its inputs and outputs. The framework validates this schema at registration and at runtime, preventing type mismatches.

The **state store** is a JSON‑Schema‑backed key‑value map persisted during workflow execution. Keys are output names; values must satisfy the declared schema. This guarantees that downstream nodes receive data of the expected shape, allowing static type checkers or runtime validators to catch violations early.

During execution, n8n constructs the graph on‑the‑fly. Node outputs are wired to the next node’s inputs. A `DecisionNode` evaluates `conditionFn(ctx)` and follows the matching edge, enabling branching, looping, or termination without a pre‑defined graph. Trade‑off: dynamic wiring gives flexibility but incurs a runtime cost compared to static graphs.

```ts
import { ActionNode, NodeContext } from 'n8n-core';

class FetchUserNode extends ActionNode {
  static name = 'fetch_user';
  static schema = {
    inputs: { type: 'object', properties: { userId: { type: 'string' } }, required: ['userId'] },
    outputs: { type: 'object', properties: { data: { type: 'object' } } },
  };

  async execute(ctx: NodeContext) {
    const { userId } = ctx.inputs;
    const res = await fetch(`https://api.example.com/users/${userId}`);
    const data = await

## Hands‑On Example: FAQ Bot with Dynamic Routing

1️⃣ **Build the skeleton**  
   *Start → UserQuery → LLMNode → DecisionNode → ResponseNode.*  
   Add a *Webhook* node (`POST /faq`) that receives `{ "question": "How do I reset my password?" }`.  
   Connect it to a *Set* node storing `{{$json["question"]}}` as the workflow variable `userQuery`.  
   Next, attach an *OpenAI* (or your LLM) node with the prompt:  
   ```json
   {
     "prompt": "You are a helpful FAQ assistant. User says: {{ $json.userQuery }}\nProvide intent and answer.",
     "temperature": 0.2
   }
   ```  
   The node outputs `intent` and `answer`.

2️⃣ **Embed conversation context**  
   Use a *State* node to persist `history`.  
   ```js
   return {
     intent: $json.intent,
     history: $node["State"].value.history.concat($json.question)
   };
   ```  
   Subsequent nodes read this state to maintain continuity.

3️⃣ **Dynamic edge selection**  
   A *Switch* node receives `$json.intent`.  
   * `billing` → edge to *BillingResponse* node.  
   * `technical` → edge to *TechSupport* node.  
   * `other` → fallback edge to *GeneralAnswer* node.  
   Example: if `intent` is `billing`, the workflow jumps straight to *BillingResponse*, which formats a reply using the stored history.

4️⃣ **Error handling**  
   Attach an *Error Trigger* to the workflow.  
   Inside, add a *Set* node that logs `{{$node["Error"].json.message}}`.  
   Follow with a *Send Message* node (e.g., Slack, Telegram) that replies:  
   ```text
   Sorry, something went wrong. Please try again later.
   ```

**Result**  
The bot classifies intent, routes to the correct answer node, and handles errors while preserving context.

## Common Mistakes & How to Avoid Them

- **Do not store raw embeddings in state**  
  Embeddings can be 1536‑dim vectors (~12 KB each). Persisting them bloats the graph and slows lookups. Instead, compress with a lightweight codec (e.g., zstd) or hash the vector to a 64‑bit fingerprint and keep the full vector in an external vector store.  
  ```js
  const hash = crypto.createHash('sha256').update(embedding).digest('hex').slice(0,16);
  state.set('embHash', hash);
  ```

- **Always set a timeout on `LLMNode` calls**  
  Without a timeout, a stalled API keeps the entire workflow frozen. Use n8n’s `node.setTimeout()` or the HTTP request node’s `timeout` field. A 30 s default balances reliability and speed.  
  ```yaml
  nodes:
    - name: LLMNode
      type: n8n-nodes-base.httpRequest
      params:
        url: https://api.openai.com/v1/chat/completions
        timeout: 30000
  ```

- **Prevent infinite loops by validating `DecisionNode` edges**  
  Check that each condition resolves to one of the predefined next nodes. Reject or log any condition that points to an undefined edge.  
  ```js
  const allowed = ['success', 'fallback', 'error'];
  if (!allowed.includes(condition)) throw new Error('Invalid edge');
  ```

- **Sanitize LLM output before downstream use**  
  Strip control characters, escape HTML, and enforce a schema (e.g., `JSON.parse`). Reject or truncate any output that exceeds size limits or contains suspicious patterns.  
  ```js
  const clean = output.replace(/[\x00-\x1F\x7F]/g, '');
  ```

Edge cases such as vector store unavailability, API rate limits, or malformed schemas are mitigated by these practices, keeping the agent robust and efficient.

## Production Checklist: Observability, Security, & Cost

- [ ] **Structured Logging**  
  Log every node with `timestamp`, `nodeId`, and `outcome`. Push to a Loki/Prometheus stack.  
  ```js
  const log = (nodeId, outcome) => {
    const payload = { ts: new Date().toISOString(), nodeId, outcome };
    fetch('http://loki/api/v1/push', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        streams: [
          {
            stream: { job: 'n8n' },
            values: [[Date.now() + ' ' + JSON.stringify(payload)]]
          }
        ]
      })
    });
  };
  ```

- [ ] **Alerting**  
  Configure Grafana Alerting for:  
  * Edge failures (`node_status = 'failed'`)  
  * LLM quota limits (`tokens_used > quota * 0.9`)  
  Trigger email/SMS when thresholds are crossed.

- [ ] **Secure Secrets**  
  Store API keys in n8n’s encrypted credentials store. Never hard‑code them. Reference via `{{ $credentials.apiKey }}` in workflows.

- [ ] **Cost‑Effective LLM Usage**  
  Batch LLM calls: send a single prompt with multiple queries, cache embeddings using a hash key (`hash(prompt)`). Reuse cached embeddings to cut token usage.

- [ ] **Idempotent State Updates**  
  Before writing, read the current value. If `current === newValue`, skip the write. Add a `lastUpdated` timestamp to avoid race conditions.

**Edge Cases**  
- If Loki is unreachable, fall back to local rotating logs.  
- For idempotency, use optimistic locking or a `version` field to prevent concurrent writes.

This checklist ensures your n8n agent is observable, secure, and cost‑efficient.

## Conclusion & Next Steps

- Structured state and dynamic graphs cut monolithic complexity by separating concerns into reusable nodes and a graph that can be modified at runtime. This gives clear data lineage and easier debugging compared to a single monolithic pipeline.  

- Scaling is straightforward: attach an n8n‑operator to a Kubernetes cluster or deploy the workflow as a serverless function. A simple Helm chart:

```yaml
n8n:
  replicas: 3
  resources:
    limits:
      cpu: "1"
      memory: 512Mi
```

- Experiment with custom node types—e.g., a prompt‑template node that pulls context from a vector store, or a knowledge‑base node that queries a GraphQL API. These extensions let you tailor the agent’s behavior without touching the core framework.  

- Next steps: prototype a multi‑stage LLM agent, benchmark latency on Kubernetes, and publish your custom nodes to the n8n marketplace.
