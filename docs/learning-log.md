# Learning log

The three most important whys of each change, newest first. Each heading reads `<date> · <phase>: <title>`.

## 2026-12-04 · build: update the public Applied Scientist résumé

1. Counting ten-second segments makes the music result reproducible. Eight candidates, then four, then two
   cost 14 segments against a baseline of 24. Timing the pipeline would answer a different question.
2. A percentage needs its population. The caption correction fixed 80 of 100 logged product-term errors.
   A reader can use that count to judge coverage of known errors. Overall caption accuracy needs its own test.
3. A grader needs a check of its own, like an answer key tried on a deliberately wrong solution. The ski
   planner used known wrong answers and a broken-tools control. Dating the 40-of-41 result ties it to one run.

## 2026-11-11 · build: resume-book, an unlisted book behind the room

1. **Hidden is not private, so write the check both ways.** `/book/` is reached only from a book in the room,
   but the door is a plain link in `index.html` and the repo is public. So the pages carry `noindex`, and
   `check.py` now fails if a feed or the search index names the book, or any other page links it: the usual "every page
   is listed" rule, turned around for one folder. It is like a blinded trial, where the check is that the label
   never reaches the people who must not see it. Trade-off: one more rule to keep. Risk: `noindex` is a request
   that well-behaved crawlers honour; copies made before it was read, or by others, stay out of reach.
2. **Keep an exception in its own folder.** The pages build from `tools/book/src/`, which the feed and search
   builds never read, instead of from `tools/posts/src/` with an exclusion list in each build. The old rules
   (no interview framing, no résumé coaching) stay exactly as they were for `/posts/`. Trade-off: a small second
   build script. Risk: a future build that globs every `src/` folder would list the book; `check.py` would fail it.
3. **A number keeps its origin, or it stays out.** The notes mark some figures as derived, some as measured on a
   reproduction, and some as withdrawn estimates. The pages use the first two with their origin stated and leave
   the withdrawn ones out, like reporting a simulated effect as simulated. Trade-off: two stories have no headline
   accuracy number. Risk: About and the book are written apart, so the same project can drift between
   them; a change to one should prompt a look at the other.

## 2026-11-11 · fix: review nits deferred from PRs #4 to #11

1. **A test that cannot fail proves nothing.** The Markdown check's code case `ops[op](a, b)` passed with or without
   the code-skipping it was meant to test, since the space already kept it from matching the link pattern. Each fix
   to the checker and the build began with a test seen failing on the old code: 8 of them, plus 7 that pin behaviour
   already right. The CSS, licence and dev-tool fixes had none. Like a smoke alarm, a check is only trusted after it
   has gone off once on purpose. Trade-off: more test lines than fix lines. Risk: a coverage test written to pass can still assert the wrong thing; the fresh reviewer re-ran the 8
   against the old code.
2. **Read the field you mean.** The card count came from the whole card's text, so a topic named "Top 3 posts" with
   no count would have passed. It now reads the `<span>` only, as a form validator reads the field, not the page
   around it. Trade-off: the parser tracks one more state. Risk: a nested span confuses it, which shows up as a
   "no count" finding, not a silent pass.
3. **Measure the layout, then pick the number.** The bar's links wrapped between 700 and about 940 px. The fix is a
   breakpoint from a measurement in Chrome (a 376 px cell), set in `em` so a larger default font moves it too.
   Trade-off: two rows of bar up to 960 px. Risk: another browser's text metrics differ slightly; the breakpoint
   leaves 20 px of room with overlay scrollbars and 5 px with a classic 15 px one.

## 2026-11-11 · docs: architecture map, README trimmed

1. **Write the map from the code, not from the specs.** Specs say what a module should do on the day it was
   approved; the code says what the site does now. `docs/ARCHITECTURE.md` was drafted from the files it names, as a
   surveyor walks the ground instead of copying the old plan, and a fresh reviewer then checked each claim and found
   four wrong ones, such as the order of the builds. Trade-off: the map has to be kept up by hand. Risk: it drifts
   like the README did, so it says the code wins and lists only where things are, not how they work, which drifts
   slower.
2. **One home for each fact.** The README had grown its own copy of the layout and the steps for adding a post, and
   both went stale with version 2. It now holds a few links and two commands, and the map holds the layout.
   Trade-off: a reader clicks once more. Risk: none beyond that click.
3. **A follow-ups list makes gaps visible.** A known gap written down where the next reader looks gets weighed;
   one kept in a review comment is forgotten. Trade-off: the list must be pruned as items close. Risk: it turns
   into a wish list, so each item says why it waits.

## 2026-11-11 · build: post-claims, posts say what their code checks (PRs #22 to #24)

1. **Fact-check apart from the copy-edit.** `post-voice` left about 45 sentences that claim more than their code
   shows word for word, and listed them, so each correction could be judged on its own. A newspaper runs the
   copy desk and the fact-check as two passes for the same reason: a changed fact hides easily inside a style
   change. Trade-off: a second round of three PRs. Risk: a list made during another task can miss sentences;
   this round found more of the same kind, such as `attention-scaling`'s "Most queries", `recsys-features`'s
   "most expensive" and `lora-from-scratch`'s meta description, and fixed them in the same PRs.
2. **Narrow the sentence, do not grow the evidence.** The fix was always prose: "every claim" became "most
   claims", or the sentence names what is checked against what. Adding an assert would have been code, which the
   spec keeps behind the owner's OK. Trade-off: some sentences now claim less than the post could prove with one
   more line of code. Risk: "most" is a judgment, so each PR lists the unchecked claims behind it.
3. **An assert is a bound, not a value.** `p-values` asserts only `p_unpaired > 0.15`, so "about 0.2" passed
   every build while the code gives 0.254. A passing test says the number is inside the fence, not where in the
   fence it sits, so each number in a sentence was re-run from the post's own code. Trade-off: a helper run per
   number. Risk: a seeded number can shift with the library version or thread count, and no assert notices. The
   LoRA page's \(6 \times 10^{-6}\) reads \(9.5 \times 10^{-6}\) when torch runs on one thread, still inside its
   `1e-4` assert.

## 2026-11-11 · build: post-voice PR 8, the last posts and the gate removed

1. **Take the scaffolding down once the wall stands.** The voice check guarded one migration, not a permanent rule.
   Its baseline freezes every number as of `28b63c9`, so keeping it would block any future fix to a post. PR 8
   deletes the check, its tests, the baseline and both gate steps, which leaves `gates.sh` and `CONSTRAINTS.md`
   byte-identical to before the module. Trade-off: later prose edits lose the number guard. Risk: a future edit can
   change a prose number or a table unnoticed; the builds still run every assert, so code stays checked.
2. **Prove completeness on the committed tree.** `voice_check.py --final` passed on the commit just before the
   removal. It shows every one of the 59 posts changed its prose with its evidence intact. Running it on a
   commit, not on a working copy, leaves the evidence in history, like a final inspection signed before the
   scaffolding comes down. Trade-off: one extra commit boundary in the PR. Risk: none; the check reads only files.
3. **Say whose results they are.** `text-to-music-2026` explains other people's music models. Its new closing says
   every measured result comes from a cited paper and its code is pseudocode, and each "I" covers only the page's
   own derivation. Trade-off: the page claims less than a reader might assume. Risk: an old sentence elsewhere could
   still blur the line, which is what the PRs' findings lists are for.

## 2026-11-11 · build: post-voice PR 7, recommender systems and ML systems

1. **The spec's list decides which pages are references.** A drafter read the two system-design posts as reference
   pages and gave them only two moves. The spec counts exactly five reference pages, the cheat sheets and quick
   references, so these two went back for all five moves. A judgment call about scope belongs to the written spec,
   not to whoever happens to draft, like a style guide that lists its exceptions instead of leaving them to each
   editor. Trade-off: a closer reading of the spec per PR. Risk: a future post that really is a reference needs the
   spec updated first.
2. **A simulation's numbers carry its assumptions with them.** Each recommender opening quotes a simulated result
   (0.516 recall from the two-tower model, an AUC of 0.725 from a leaky feature), and each closing names what the
   simulation assumed: one seed, choices that depend only on taste and popularity, true grades instead of logged
   clicks. Trade-off: every post ends on caveats. Risk: a reader skips the closing, so the openings say "simulated"
   too.
3. **Production advice stays impersonal.** These posts describe how production systems are built, which invites a
   false "in production I". Every "I" here is for the post's own simulation ("the point-in-time join I build
   below"), and the advice stays in the impersonal voice it already had. Trade-off: the posts cannot claim
   experience they do not show. Risk: none new; the reviewer checks each "I" against the code.

## 2026-11-11 · build: post-voice PR 6, LLMs and generative AI

1. **Other people's systems stay theirs.** These posts discuss models, kernels and libraries the author did not
   build: FlashAttention's CUDA kernels, Llama, LangGraph, HNSW. Each "I" is for the post's own NumPy or PyTorch
   reconstruction, and each limit names the line between the two ("the speedups quoted above are the paper's own
   measurements", "the LangChain and LangGraph snippets were not run"). It is like a lab notebook that cites a
   colleague's result instead of copying it in as your own. Trade-off: the posts sound smaller than the systems they
   explain. Risk: a reader skimming the opening may still assume the author built the system, so the opening
   numbers come from the post's own code or arithmetic.
2. **Arithmetic is evidence, but not measurement.** Several openings lead with a computed number: 14 GB read per
   token, 2 GiB of KV cache, 30.72 GB per exact-search batch. These are exact for the stated shapes, but they are not
   timings, and the limits say so ("not how fast a kernel runs"). Trade-off: no wall-clock numbers. Risk: a cost
   model hides real overheads, which is why each post calls it a model.
3. **A toy that reproduces a shape is enough to argue a shape.** The RLHF toy has one prompt and length as the only
   feature, yet it reproduces reward over-optimization: the reward model's score climbs while true reward falls.
   The limit keeps the claim to that shape, not where the turn comes for a real model. Trade-off: no claim about
   scale. Risk: a vivid toy can be over-read, so the closing points to Gao et al. for the real-model curve.

## 2026-11-11 · build: post-voice PR 5, probability

1. **A test is not a proof, so the limit says which one it is.** Where the probability posts check a formula, they do
   it at a few parameter values. That catches a wrong formula or a mixed-up convention, but it does not prove the
   formula for every input, and the cheat sheet's new limit says so. It is like weighing three loaves to check a
   scale: a broken scale shows, a good one is not certified. Trade-off: one more caveat on a page meant to be quick.
   Risk: a reader may trust the formulas less than they should; the linked posts carry the derivations.
2. **An open question names its next tool.** Each closing paragraph says what the post's model cannot answer and
   what to reach for: the beta-binomial for correlated trials, Weibull or Kaplan-Meier when the hazard is not
   constant, a zero-inflated model for excess zeros. Each tool comes from the post's own pitfalls. Trade-off: the
   ending points away from the post. Risk: a named tool can look like an endorsement, so it must already be in the
   post.
3. **Some lines are load-bearing.** `coin-flips-normal-approximation` holds the one credit the `post wording` gate
   allows, so its drafter was told to leave that line exactly as it was. A rewrite has to respect every gate, not
   only the voice check. Trade-off: one line in one post is off limits. Risk: a gate that greps for a word can be
   tripped by an innocent sentence, which is why the wording gate runs before every push.

## 2026-11-11 · build: post-voice PR 4, statistics and experimentation

1. **Change the voice, not the claim.** `causal-inference` had an overstated sentence written in "we". The spec
   forbids "we" and also forbids hiding a correction, so only the pronouns changed, which made it passive ("where the
   true answer is known") and the overstatement went on the findings list. It is like correcting a typo in a quote
   without changing what the speaker said. Trade-off: the sentence still overstates until its own fix. Risk: an
   impersonal rewrite can drift in meaning, so the reviewer compares it with the original.
2. **Say what a simulation builds in.** A test that plants an assumption and then recovers it shows the method
   works, not that the assumption holds. So the new limits say so outright: "each simulation here is built so that
   its method's assumption holds, except the DiD run that breaks it on purpose". Trade-off: the posts sound less
   sure of themselves. Risk: a reader may take the limit as doubt about the maths, which the asserts do settle.
3. **Put the assert into words.** An assert such as `abs(wald - 2) < 0.15` proves a result, but few readers parse it.
   One sentence after it ("the Wald ratio lands within 0.15 of the compliers' 2") makes the evidence readable.
   Trade-off: a few words of the 10% growth budget. Risk: the sentence can round the assert into a stronger claim, so
   each one quotes the bound the code checks.

## 2026-11-11 · build: post-voice PR 3, machine learning fundamentals

1. **An overstated sentence stays as it was, and goes on a list.** Six existing sentences in six posts claim more
   than their code shows, such as "checks each claim in code" and "each with a small experiment". Turning those into
   "I check …" would make the overstatement the author's own, and quietly fixing them would hide a correction in a
   style diff. So they stay word for word, and the PR lists them for their own fix, like an erratum filed apart from
   the next edition. Trade-off: known soft spots stay live until that fix. Risk: the list lives in a PR description,
   so the next session must carry it forward.
2. **Name the kind of evidence.** The new limits say which claims the code measures and which it only argues or
   cites: "argued, not measured", "cited, not reproduced", "I train no deep network". A reader can then weigh each
   claim. Trade-off: more caveats in a post that is already careful. Risk: a limit can undersell a claim the code
   does check, so the reviewer reads each one against the code.
3. **Draft in parallel, check in series.** Three drafters each took a few posts in their own scratch copy. Then the
   author read every new sentence, and a fresh reviewer checked them against the code, like three proofreaders where
   only the last one signs off. Trade-off: two readings per post. Risk: drafters share one brief, so a blind spot in
   the brief repeats across 11 posts; the brief now says how to handle an overstated sentence.

## 2026-11-11 · build: post-voice PR 2, the 3-post pilot

1. **Pilot on three kinds of post first.** `dropout` is a mechanism, `ab-testing` an experiment and `position-bias` a
   long-form page, so the voice gets tried on each shape before 56 more posts copy it. A tailor makes a toile before
   cutting the good cloth. Trade-off: the owner reads the pilot before PR 3, which holds up the rollout. Risk: if a
   fourth kind of post (a cheat sheet) needs something different, the pilot can't show it; the spec gives those
   only the opening and limits moves.
2. **Lead with a number the post already proves.** Each new opening gives a result from the post's own table,
   simulation or caption, such as `dropout`'s training MSE of 0.03 on noisy points against a test MSE of 0.17 on the
   true curve. The definition comes second. Trade-off: the opening is denser. Risk: a number lifted from its table
   can lose its conditions, so each one gets its limit nearby ("one sine-wave task averaged over four seeds").
3. **Name the limits from what the code does.** Each closing paragraph lists what the post's code assumes (the
   simulation knows the true propensities; users are independent and the effect stays constant). It doesn't list
   generic caveats. Trade-off: the 10% growth cap leaves room for about one paragraph. Risk: a limit can
   still be framed wrong, which only a reader catches, so the reviewer checks each one against the code.

## 2026-11-11 · build: post-voice PR 1, the voice check and its baseline

1. **Freeze the evidence before touching the words.** `voice_check.py` records each post's code blocks, tables,
   inline code, maths, headings, links and prose numbers in `voice-baseline.json`, taken from `main` before any
   edit. Like photographing a crime scene before anyone walks in: later PRs can reword freely, and the check shows
   nothing else moved. Trade-off: a 78 KB generated file lives in the repo until PR 8 deletes it. Risk: if someone
   regenerates the baseline after an edit, the check would bless that edit, so it refuses to overwrite itself.
2. **Compare numbers, spans and links as sets, not text.** A rewrite may move "17,000 weights" into another sentence,
   say "4 seeds" because the code says `seeds = 4`, or reuse \(p\) in a sentence about a table. So a prose number
   passes if the post already had it in its prose, code, tables, inline code, maths, headings or reference list, and
   fails if it is new or gone; inline code, maths and links follow the same rule. Trade-off: repeating one, or
   dropping one of two mentions, is not caught, nor are "half", "twice", a lost minus sign or a comma list like
   "64,128,256", which reads as one number. Markdown credit lines are prose too: only their links and numbers are
   guarded. Risk: the check can't tell whether a number still means the same thing, which is why a fresh reviewer
   reads every new sentence.
3. **Parse the way the build does.** The check splits a source with the same line rules as `tools/leetcode/build.py`
   (fences, `|` tables, `\[` blocks, `##` headings), so it sees the post the reader sees. On the 4 long-form pages it
   leaves out only `reading-shell`'s own header, nav and aside, by class, so a new callout counts as prose.
   Trade-off: if the Markdown engine gains a new block type, the check must learn it too. Risk: a block it doesn't
   know counts as prose, so only the numbers in it stay guarded.

## 2026-11-11 · build: expert accuracy pass over all 90 posts

1. **Fix facts apart from style.** This pass changed only claims that a specialist in each field would mark wrong or
   out of date: 14 edits in 13 of the 90 posts. Wording, structure and voice wait for `post-voice`. It is like a paper's
   errata versus its next draft: an erratum lists one fix per claim, so a reader can check each one. Trade-off: two
   passes over the same posts instead of one. Risk: `post-voice` later rewrites a fixed sentence and brings the old
   claim back, so its reviewer should read this PR's list.
2. **Split reviewers by field, not by file count.** Ten reviewers each took one field (statistics, LLMs, recommender
   systems, algorithms and so on), so each read posts it could judge. Like peer review, a paper goes to someone who
   knows its area. Trade-off: the groups are uneven, from 6 to 16 posts. Risk: a post spanning two fields was
   checked from one side only.
3. **Leave what you cannot verify.** Reviewers left 37 doubts unedited because they could not confirm them
   from what they knew, among them 2026 paper details and whether a library is still maintained. A wrong
   "correction" on a public page is worse than a cautious sentence. Trade-off: some soft spots stay live. Risk: those
   doubts live only in the PR description, so nothing reminds anyone to come back to them.

## 2026-11-11 · build: site-search

A search box on the Posts and LeetCode lists, over all 92 entries, from a 65.5 KB index (21.7 KB gzipped).

1. **Index the labels, not the books.** The index holds titles, summaries, tags, sections and headings, not full
   text, which would cost 25 times as much. It is like a library catalogue: you find the book by its card, then open
   it. Trade-off: a word that appears only in a post's body is not found. Risk: a post whose title and headings never
   name its key term cannot be reached by that term; the 13 golden queries guard the cases we know about.
2. **Keep the ranking pure and test it like a function.** `rank()` takes entries and a query and touches no page, so
   `node --test` checks its rules (exact beats prefix, title beats summary, every word required, stable ties) and the
   golden queries on the real index. It is like validating a model offline on a fixed test set before shipping it.
   Trade-off: the box itself (focus, URL, failure message) is checked only in a browser. Risk: the golden queries
   were picked by the designer, so passing them proves no regression, not good quality.
3. **Add it so that losing it costs nothing.** The script inserts the box, fetches the index only when the box is
   first used, and removes the box if the index fails, so without JavaScript or the index the lists work as before.
   It is like a lab's optional add-on instrument: unplug it and the main bench still runs. Trade-off: no box at all
   without JavaScript. Risk: query and index text reach the page by `textContent` only; one `innerHTML` added later
   would let a crafted `?q=` link inject markup.

## 2026-11-11 · build: posts-index

Topic cards, an article count and a topic filter on the Posts (9 cards, 61 articles) and LeetCode (6, 31) lists.

1. **Let the URL hold the filter.** A card is a plain link to `#probability`; CSS hides every other section while
   one is the URL's target. There is no JavaScript and no saved state, so a shared link opens filtered and the back
   button undoes a filter for free. It is like a bookmark in a binder: the tab you open to is the state. Trade-off:
   the filter needs `:has`, and only one topic can be chosen at a time. Risk: an id that changes breaks the shared
   links and the post pages' topic links; the fragment check catches it.
2. **Fail safe, not blank.** The rule only hides sections when one of them is targeted, so a browser without
   `:has` drops the rule and shows every section, and each card still jumps to its own. It is like a lab door that
   unlocks when the power fails. Trade-off: those browsers get a jump, not a filter. Risk: a later rule that hides
   sections by default would turn the same failure into an empty page.
3. **Check the numbers the page states.** Each card says how many posts its topic holds, so the site check now
   counts each section's rows and fails on a section with no card or a card whose count differs. It is like
   checking that a table's row totals add up before it goes in the paper. Trade-off: it reads the markup the two
   templates write, not every possible layout. Risk: it proves the count, not that the filter looks right; that is
   the browser check's job.

## 2026-11-11 · build: reading-shell layout

Second of the spec's two PRs: the layout itself, on 90 posts, two lists, About and 404.

1. **Let code grow toward the empty side.** The side column holds the right of the text and the left was empty,
   so code and tables of 5 or more columns grow left only, ending at the text's right edge, and only as far as their
   longest line needs (up to 1040 px). It is like a wide figure in a book taking the free margin, never the one with
   the notes. Trade-off: code blocks of different lengths start at different left edges. Risk: the room on the left
   is computed with a container unit (`100cqw`); a browser without it would let a long block run off the page.
2. **Switch the layout on by what a page holds, not by a list of pages.** `body:has(.post-body)` widens any page
   that holds an article, so every post gets the grid and the home, lists, About and 404 keep 760 px with no
   per-page class. It is like a lab rule for "any sample that contains X" instead of a list of sample ids: a new
   post is covered without anyone remembering it. Trade-off: it needs `:has`, which Firefox gained only in late 2023.
   Risk: a future page that reuses `.post-body` for something else gets the wide grid too.
3. **Check the pages that skip the template.** Two templates regenerate 86 posts, but 4 long-form pages, About and
   404 are edited by hand and could quietly keep the old markup. The site check now fails on a reading page without
   the two font preloads, or an article without its side and text columns. It is like an extra checklist line for
   the samples prepared by hand, outside the automated pipeline. Trade-off: it reads class names as plain strings.
   Risk: it proves the columns exist, not how they look; that is still the browser check's job.

## 2026-11-11 · build: reading-shell

First of the spec's two PRs: the fragment-link check alone, before the layout moves any heading.

1. **Guard the doors before moving the walls.** The new layout rewrites every article's header and About's frames,
   so an id could vanish and its links (a contents entry, a room portrait) would quietly land at the top of the
   page. The check comes first, while all 708 local fragment links resolve, so any break in the shell PR shows up
   as a red line. It is like taking a baseline measurement before changing the experiment. Trade-off: a separate PR
   to review. Risk: the check reads ids from the HTML file, so an id that only JavaScript adds would be reported.
2. **Each red test must fail for its own reason.** A link to another page, to a folder page and to the same page
   take three different paths through the code, and same-page links (703 of the 708) skipped the old link check
   entirely. One test per path, each seen failing first, is like a control for each condition instead of one shared
   control. Trade-off: three tests where one would look tidier. Risk: a fourth link shape, such as `?q#x`, has no
   test of its own.
3. **Reuse the resolver, do not copy it.** `link_ok` already knew how a link becomes a file (case-exact, never
   above the root), so that part moved into `target()` and both checks share it, like one calibrated instrument used
   for two measurements. Trade-off: touching a working function. Risk: a change to `target()` now moves both checks
   at once, which is why the 78 older link and page tests still run beside the new ones.

## 2026-11-11 · build: blog-theme

1. **Swap the values, keep the names.** Every rule asks for `var(--bg)` or `var(--font-body)`, so the reading pages
   change by redefining about a dozen tokens at `:root`, and the room keeps its look by redefining them again on
   `body.home`. It is like a config file per experiment: the code stays the same and only the settings differ.
   Trade-off: the two surfaces share token names, so a new token must be set in both places. Risk: a token set only
   at `:root` leaks the reading value into the room, which is why a test pins all 22 of the room's colours.
2. **A gate must follow the thing it guards.** The contrast test used to read only the `:root` blocks, so moving the
   room's colours under `body.home` would have taken them out of the test without a single failure. It now reads all
   four palettes and fails if any block is missing, like a lab checklist that lists every sample by name instead of
   "the samples in fridge A". Trade-off: the test finds blocks by their exact opening lines, so reformatting them
   means editing the test. Risk: a fifth palette added later would be missed until someone adds it to `PALETTES`.
3. **Pay for a font only where it shows.** The three font files live in the repo, and a browser downloads a face only
   when some text on the page uses it. The home names neither new font, so it requests nothing new, and the italic
   loads only on pages with italic text. It is like a library ordering a book only when a reader asks for it.
   Trade-off: until `reading-shell` adds preload tags, a reading page may draw in the fallback font for a moment
   (`font-display: swap`). Risk: five characters outside the Latin subset fall back to the next font in the stack.

## 2026-11-11 · build: post-feeds head tags

1. **One function writes the tags.** `head_tags()` in `tools/leetcode/build.py` makes the canonical link, feed link,
   JSON-LD and Markdown alternate for both builds, and its output was pasted into the six hand-written pages. It is
   like a rubber stamp instead of hand-lettering 94 labels. Trade-off: the six hand-written pages do not follow a
   later change to the function. Risk: they drift, and `check.py` sees only what it checks: a missing or wrong URL,
   JSON that does not parse, an email, but not a renamed author.
2. **A canonical link names the original.** The same post answers at `/posts/x/` and `/posts/x/index.html`; the
   canonical link tells a crawler which one to index, like a DOI that names the paper among its mirrors. Trade-off:
   one more line per page. Risk: a canonical that points at another page quietly drops this one from search, so the
   check requires exactly one, equal to the page's own URL.
3. **Two renderings of one source must agree.** The page drops a link to an unwritten post, but `index.md` is the
   raw source, so the link stayed live there. `check.py` now runs the page's link check on every Markdown link
   outside code, like proofreading the PDF and the HTML version of a paper, not just one. Trade-off: the build does
   not unlink, so such a link now fails the gate instead of waiting for its post. Risk: a regex is not a Markdown
   parser, so an unusual link shape could slip past.

## 2026-11-11 · build: post-feeds feed files

1. **Same input, same bytes.** The feed build reads no clock: dates come from the posts' fixed dates, and ties keep
   the listing's order. It is like a seeded experiment, where rerunning gives the identical table. Trade-off: no
   `lastBuildDate` or `lastmod`, which feed readers and crawlers would like. Risk: a "now" added later would make
   every rebuild a change, and the rebuild gate would fail on every run.
2. **Leave out the field instead of filling it.** RSS's `author` must be an email, and the site's feeds carry none,
   so the field is omitted and `check.py` fails on any email in a feed file. It is like dropping a column that
   would identify a patient instead of hoping no one reads it. Trade-off: feed readers show no author name. Risk:
   the email pattern skips `name@1.2.3`, so a CDN pin is not a finding, and an address with an unusual shape could
   slip past.
3. **A check must fail when its subject is gone.** The feed rules switch on once `tools/feeds/build.py` exists and
   then require every output, like a lab check that flags a missing sample instead of skipping that row. Trade-off:
   the rule depends on a file existing, which a test pins down. Risk: renaming the build file switches the rules off
   quietly, so a rename must update `check.py` too.

## 2026-11-11 · understand: CI hardening from the site-baseline review

1. **Give a pattern one way to match.** The scrubber read `< >` as one tag or as three characters, so each such gap
   doubled the work, like a maze where every fork leads to the same room. A `<...>` now counts as a tag only if
   it holds a letter or digit that no other branch can read, so `< >`, `<%20>` and `<&nbsp;>` are read piece by
   piece, and each gap has one reading. Trade-off: a harder pattern, split into named parts. Risk: three quicker
   fixes each fell short. A possessive repeat missed `%20`, "a tag starts with a letter" missed `<1>` (a punctuated
   term printed in clear text), and "a tag holds a letter" left `<&nbsp;>` slow. Tests and two fresh reviews
   caught them. The final rule accepts the same gaps as the old one on 111,150 test strings.
2. **Measure the slow case in a test.** The new test times crafted lines: seconds to minutes before (90 s for 24
   `<%20>` gaps on one machine), milliseconds after.
   Trade-off: a timing test can flake on a slow machine, so it allows 1 s for a case that takes milliseconds.
   Risk: the bound is loose enough that a smaller slowdown would pass.
3. **Cancel stale PR runs, never `main`'s.** A newer push to a PR makes the older run pointless. Each commit on
   `main` is live, though, so each one gets its own concurrency group and finishes its own check. One shared
   group was not enough: GitHub keeps one waiting run per group and cancels it when a third push arrives.
   Trade-off: quick merges run in parallel and cost more minutes. Risk: none beyond those minutes.

## 2026-11-10 · stop the bleeding: site-baseline (gates script, CI, protected main)

1. **Fail closed.** A check that cannot see its input should say no, not yes, like a smoke alarm that beeps when its
   battery is gone. `check.py` now exits non-zero when the denylist has no terms, so an unset CI secret turns the
   run red. Trade-off: a PR from a fork, which gets no secrets, always fails. Risk: someone "fixes" that by
   allowing an empty list, which would make the privacy gate pass on nothing.
2. **Scrub at the one exit, not at each print.** Every line `check.py` prints, tracebacks included, goes through
   one scrubber, like one security gate at an airport instead of a guard at every shop. A term shows as
   `[term #3]`. Trade-off: local debugging needs `--show-terms`. Risk: commands outside `check.py` are not
   scrubbed, so privacy runs first and stops the run, and the wording gate prints names and counts, never lines.
   Hiding too much leaks as well: a label inside `planning` would mark `ann` as private, so the scrubber hides only
   whole words, with the same word gaps that detection uses. Making those gaps match found a term already on `main`.
3. **The same script locally and in CI.** `scripts/gates.sh` is the only place the gates are written, like one
   recipe card used at home and in the restaurant. Trade-off: CI must install the post code's exact packages
   (`requirements-ci.txt`, every package locked by hash, because post code runs while the denylist is on disk). Risk: numbers can differ on Linux; if a post fails only there, stop and report it
   rather than loosen an assert.

## 2026-11-10 · stop the bleeding: capability map v4 and seven module specs (PR #2)

1. **Specs merge before any build.** Each build session starts from one written source instead of a chat.
   Trade-off: a large docs PR. Risk: specs drift from the code, so each spec lists the code facts it relies on.
2. **Freeze the evidence, then reword.** Like sealing lab results before editing the paper's prose: `post-voice`
   checks by hash that code, tables and numbers stay the same while the framing changes. Trade-off: a temporary
   check and a baseline file. Risk: a new sentence can still be untrue, so a fresh reviewer reads every one.
3. **Measure our own content before copying a layout.** Like checking a recipe against what is in your kitchen:
   530 of 585 code blocks are wider than the reference's 720 px column, so code gets a wider column. Trade-off: the
   design departs from the reference where the data differs. Risk: a few measures rest on small samples; the specs
   say which.
