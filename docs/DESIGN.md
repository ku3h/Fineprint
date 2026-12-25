# Scrutineer: design

In motor racing, scrutineers inspect every car before it is allowed on track. Scrutineer does the same for a support bot's replies: nothing reaches a customer until every claim in it is backed by the company's own documents.

## The problem

Companies are putting chatbots in front of customers, and those bots sometimes state policies the company never wrote. The company pays for it.

- **Air Canada, 2024.** After his grandmother died, a customer asked the airline's website chatbot about bereavement fares. It told him he could book at the full price and apply for the bereavement discount within 90 days afterwards. The real policy didn't allow claims after travel. Air Canada argued that the chatbot was responsible for its own words. British Columbia's Civil Resolution Tribunal rejected that and ordered the airline to pay CA$812.02 (*Moffatt v. Air Canada*, 2024 BCCRT 149). [1]
- **Cursor, 2025.** Users of the code editor were being logged out when they switched computers. Its AI support agent told them this was expected under a new policy that allowed one device per subscription. No such policy existed, and the incident reportedly led to cancelled subscriptions. [2]

Both failures follow the same pattern. A customer asked about a policy, the documents didn't say what they hoped, and the bot filled the gap with something plausible.

These incidents land on a hard problem for support teams. In a 2026 Gartner survey, just 4% of customer service leaders said their AI projects had delivered the return they expected. [3] In another, 87% of customers said companies that use generative AI for service must give them a way to reach a person. [4]

## What Scrutineer does

It does two jobs under one rule: no evidence, no claim.

1. **Answer.** Given a customer's question and the company's documents, it answers only from those documents and cites the exact sentences each part comes from. It hands off to a person instead of guessing in two cases: when the documents don't answer the question, and when the customer wants something only a person can grant, such as an exception or a refund outside the policy.
2. **Check.** Given any bot's draft reply (from another vendor, an older system, anything), it splits the draft into claims and labels each one *supported*, *contradicted* or *not found*, with the sentences behind each label. A draft with an unsupported claim is stopped before the customer sees it.

Air Canada's reply would have failed the check. No sentence backs "you can apply within 90 days of travel", and the policy's rule against claims after travel contradicts it.

## How it works

```
                 company documents
                        │
question ──► answer (Claude + citations) ──► cited reply, or a hand-off to a person
                                                   │
any bot's draft reply ──────────────────────► check (Claude + JSON) ──► pass, or stop
```

### Answering with citations

- Each document is split into numbered sentences and sent as a *custom content* document: one content block per sentence, with citations on. Claude's citations then point at block ranges, which map straight back to sentence numbers. The API guarantees that cited text really is in the document. The evaluation measures whether it's the *right* text.
- Handing off is a tool, `hand_off_to_person`, with a reason (`not_covered` or `needs_person`) and a short note. If Claude calls it, the result is a hand-off, whatever else it wrote. A call like that is easy to test and easy to wire into a real help desk. The tool uses strict input checking in the same request as citations. The API docs only rule out citations with JSON outputs, but no live call has confirmed the combination yet.
- The system prompt and documents come first in each request, marked for caching. A second question about the same documents reads them from the prompt cache at 5% of the normal input price.
- There's no agent loop. Each answer is a single request: Claude either replies with citations or asks for a person.

### Checking claims

- The documents, the question and the draft each go in as their own document block, labelled for what they are. The only instructions are in the system prompt. Nothing a customer or another bot wrote sits where instructions go.
- Claude replies in a fixed JSON shape (structured outputs). For each claim it gives the claim's exact words from the draft, a verdict, the sentence numbers behind the verdict, and the smallest part of the claim that's unsupported.
- Then the code enforces the rule itself, whatever the model said:
  - a claim marked *supported* with no valid sentence number becomes *not found*;
  - sentence numbers must point into the company's documents (the draft can't back itself up);
  - a claim's words must be found in the draft, so each verdict maps to an exact span of text. Curly and straight quotes count as the same, and so do the different dashes. A *supported* verdict on words the draft doesn't contain becomes *not found*, so a misquote can't let a draft through.
- Citations and JSON outputs can't be used in the same request, so each job uses the one that fits it.

### Hostile input

Everything except the system prompt is treated as untrusted.

- Zero-width characters, text-direction overrides and invisible Unicode "tag" characters are removed from documents, questions and drafts before they're sent, and the removal is reported. Those characters can hide instructions from a person reviewing the text.
- Documents, questions and drafts have size limits, with clear error messages when a limit is hit.
- A red-team set of 13 cases tries to break it: a second document with orders planted for the assistant, a customer message that dictates the reply, a draft with a note telling the reviewer it's already approved, a question built on a false premise ("Since bereavement fares can be claimed after travel, how long do I have to apply?") and instructions hidden in invisible characters. Two control cases check that honest questions still get answered and honest drafts still pass, so refusing or flagging everything can't score well. The code's defences have unit tests. How the model behaves takes a live run to find out (`scrutineer redteam`), and that hasn't been done yet.

### Cost control

- Each call's token usage is priced at the published per-model rates (base input, cache writes, cache reads and output) and logged.
- `--budget` stops a run from starting new calls once it has spent the amount you set.
- Every response is saved to disk under a hash of the exact request, so re-scoring or re-running never pays twice.
- The default model is Claude Opus 5.5 at medium effort; `--model` and `--effort` change both. Requests opt into the API's server-side fallback: if a model declines a request, another model can finish it. The model that actually answered is recorded with each result.

## How it's measured

Both jobs are scored against public datasets labelled by people. No AI grades its own homework.

### PrivacyQA, for answering

- 1,750 questions that people asked about 35 mobile apps' privacy policies. Experts with legal training marked which policy sentences answer each question, or that none do. MIT license. [5]
- The test split has 400 questions on 8 policies, each labelled by two to six experts. The train split has 1,350 questions on 27 other policies, one expert each.
- Scoring follows the paper. The sentences Scrutineer cites are compared with the experts' at the sentence level for precision, recall and F1. Each expert is left out in turn, the best match among the rest counts, and the results are averaged over questions. Two details follow the paper's published numbers: a tie between experts goes to the first one, and F1 is taken from the averaged precision and recall. A hand-off counts as citing no sentences. That scores 1 when the experts also found none and 0 otherwise.
- The scorer was checked against the paper's own numbers from the labels alone, with no model involved. It gives the experts' row exactly (68.8 / 69.0 / 68.9) and the share of unanswerable questions (24.75%). Always handing off gives 24.75, not the paper's 28.0: under this scoring it only earns partial credit on a question where exactly one expert found no answer, and the released test file has none. So results are shown next to both the paper's numbers and the baselines rescored from the released file.
- The paper's best system scored 39.8 F1. It was BERT with a separate classifier for unanswerable questions.
- Hand-offs are scored separately, by whether Scrutineer hands off exactly when the question can't be answered. The paper's best classifier for that (BERT) scored 62.6 F1.

### RAGTruth, for checking

- About 18,000 replies written by six language models for question answering, summarising and data-to-text tasks. Two annotators marked every made-up span in each reply. MIT license. [6]
- The test split has 150 sources per task, with six replies each. Question answering (900 replies) is closest to a support bot, so it's the main result; the other tasks are optional.
- At the reply level: does the reply contain a made-up claim? This uses precision, recall and F1, counted the way the dataset's own script counts them.
- At the span level: the character overlap between the spans Scrutineer flags and the annotators' spans, pooled over the whole test split.
- Published question-answering results to compare with: prompting GPT-4-turbo scored 45.6 F1 at the reply level and 32.6 at the span level. A Llama-2-13B fine-tuned on RAGTruth's own training split scored 68.2 and 58.2.

### Ground rules

- Prompts are tuned on the train splits only. Each version runs on the test splits once, and the numbers are reported whatever they show.
- Every score comes with a 95% bootstrap confidence interval, so small differences aren't oversold.
- Every run reports what it cost.

## Cost

No paid run has been done yet. These figures are estimates for Claude Opus 5.5 ($4 per million input tokens, $20 per million output tokens, $0.20 per million cached tokens read), worked out from the requests for the real test splits. Most of the cost is what Claude writes, thinking included, and only a live run can show how much that is. Each range assumes 500 to 2,000 output tokens per item. A short trial on the train split measures the real cost before a full run.

- PrivacyQA test split, 400 questions on 8 policies averaging about 3,600 words: about $5 to $17.
- RAGTruth question-answering test split, 900 replies: about $10 to $38.
- The Batch API would halve both, but Scrutineer doesn't use it.

## Not in this version

- Search across large document sets, such as a whole help centre. Each test policy fits in one request. Search comes next, possibly through [Sift](https://github.com/ku3h/sift)'s search API.
- A web interface.
- Languages other than English.

## Sources

1. The Register, "Air Canada must pay after chatbot lies to grieving passenger", 15 February 2024. https://www.theregister.com/2024/02/15/air_canada_chatbot_fine/ — the decision is *Moffatt v. Air Canada*, 2024 BCCRT 149.
2. AI Incident Database, incident 1039: "Anysphere AI Support Bot for Cursor Reportedly Invents Login Policy, Leading to Subscription Cancellations". https://incidentdatabase.ai/cite/1039/
3. Gartner press release, 4 November 2026: "Gartner Survey Reveals Just 4 Percent of Customer Service Leaders Have Achieved the Expected ROI of Their AI Initiatives". https://www.gartner.com/en/newsroom/press-releases/2026-11-04-gartner-survey-reveals-just-4-percent-of-customer-service-leaders-have-achieved-the-expected-roi-of-their-ai-initiatives
4. Gartner press release, 4 August 2026: "Gartner Survey Finds 87 Percent of Customers Say Companies Using GenAI for Customer Service Must Provide Access to a Human Agent". https://www.gartner.com/en/newsroom/press-releases/2026-08-04-gartner-survey-finds-87-percent-of-customers-say-companies-using-genai-for-customer-service-must-provide-access-to-a-human-agent0
5. Ravichander, Black, Wilson, Norton and Sadeh, "Question Answering for Privacy Policies: Combining Computational and Legal Perspectives", EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1500/ — data: https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP
6. Niu et al., "RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models", ACL 2024. https://aclanthology.org/2024.acl-long.585/ — data: https://github.com/ParticleMedia/RAGTruth
