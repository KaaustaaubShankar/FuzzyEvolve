# LLM LOOP

1.  **Create 4 islands with uniform, hill climbing, power law, and weighted sampling each with independent archives.**
    * **Uniform:** Operates as pure exploration, sampling programs from the archive randomly.
    * **Hill Climbing:** Operates as pure exploitation, consistently selecting only the highest-performing program as the parent for the next mutation.
    * **Power Law:** Ranks programs by fitness and assigns selection probability based on that rank, providing a balanced approach to improvement.
    * **Weighted:** Combines performance scores with a novelty component that favors programs with fewer offspring to prevent the search from getting stuck in "local traps."
    

2.  **Generate offspring using an LLM Ensemble.**
    * Select an LLM (GPT, Gemini, Claude, etc.) using a bandit-based strategy like **UCB1** to dynamically prioritize models that demonstrate the best relative improvement over parent programs.
    * The LLM proposes a new JSON configuration using **Diff-based edits** (targeted changes), **Full rewrites**, or **Crossover** (combining logic from two different programs).

3.  **Perform Novelty Rejection Sampling.**
    * Using an llm, judge  determines if the proposal is meaningfully novel; if it is redundant, the proposal is discarded and a new one is resampled to save evaluation costs.
    

4.  **Execute and Evaluate the Program.**
    * Run the proposed tree configuration through training to obtain a scalar fitness value.
    * Collect multi-objective feedback like parameter count and training time. 

5.  **Archive and Knowledge Diffusion.**
    * Store the full multi-objective assessment in the population archive to provide context for future mutations.
    * **Migration:** Periodically allow programs to migrate between islands to diffuse knowledge across "discovery substreams," while keeping the best-performing program on each island local to preserve its unique path.
    * **Meta-Scratchpad:** Every several generations, use a meta-agent to summarize recent evaluations and identify common optimization strategies. These insights are appended to the mutation prompts as high-level guidance.