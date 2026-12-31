---
title: "Your Hours Are the Bottleneck Now"
description: "What my first attempt at autonomous research taught me about delegating work and protecting time for decisions."
author: "Adel Bennaceur"
authorByline: true
date: 2026-12-30
draft: false
ShowToc: true
tags: ["AI agents", "automation", "productivity", "Research Engineering", "Engineering Productivity"]
---

My first attempt at autonomous research gave me a new job watching experiments. The second gave me time to think about what they meant.

I'm a machine learning engineer, and I use AI agents every day. They write most of my code and help me turn research questions into experiments. I figured I could let them run an entire experiment on their own.

I gave the agents an open research question and room to pursue it. When they chased a dead end, I had to decide whether to let the run continue, steer it in a different direction, or stop it. To make those calls, I had to follow the work as it happened. I'd given myself more to do.

The next time, I started with a smaller question. I narrowed the search space to the changes I wanted to compare and built tooling to check whether a run met its objective. Many runs could go ahead without me after that. I could start one before I finished for the day and read the results the next morning.

On the supervised runs, I had to be there while the agent worked. Some of that time was useful, but it was time I couldn't spend on anything else. Once the workflow could run while I was doing other work or sleeping, I could spend my time choosing the questions up front and interpreting the findings when they came back.

{{< article-diagram src="figures/hours-before-after.png" width="960" height="460" alt="Before the redesign, I spent time watching and correcting the agent during the experiment. After the redesign, I set up the experiment and reviewed its result while the agent ran in between without routine supervision." caption="Figure 1. Before, I had to keep watching the run. After, I could define the experiment up front and return to review the result." >}}

Which parts of the work actually needed me there?

**As AI makes execution increasingly scalable, the engineer's responsibility shifts toward defining the right problems and designing reliable systems of delegation. Human judgment belongs where it creates the most value.**

That experience gave me a simple framework I call **Sort, Shift, and Schedule**. I sort tasks by how much judgment they need, shift repeatable steps toward unattended execution once I can check the results, and schedule my day around the decisions that let other work start.

## 1. Sort the work

A parameter sweep may take hours. If I can check the data, the configuration, and each result, I can hand off most of the work. A small production change can take minutes and still warrant somebody's approval. It's easy to describe the change, and the cost of getting it wrong can be high.

**How reliably can I tell whether it worked? What happens if I get that call wrong?** The answers tell me how much of the task I can hand off.

{{< article-diagram src="figures/sort-delegation.png" width="960" height="510" alt="A matrix compares ease of verification with cost of failure. Low-cost work can use agent assistance or run unattended. High-cost work needs a human decision or an approval step." caption="Figure 2. The ease of verification and the cost of failure determine how much of a task I delegate." >}}

Here's how I sort my own work.

- **Human-led.** I decide which question to investigate, which evidence would change my mind, and what a surprising result means. An agent can collect related work or suggest explanations. I own the judgment.
- **Agent with human review.** I can ask an agent to draft training code, prepare an analysis, or make a change in a controlled environment. I review the evidence or approve the action before it has consequences.
- **Unattended execution.** A workflow can run a fixed benchmark, sweep a defined set of parameters, or generate a standard report. It checks the result and flags failures that need my attention.

The diagram has four cells because people can stay involved in different ways. On an open research question, an agent might help me explore while I decide what to pursue. On a migration, the checks might be easy to run and I'd still want a person to approve the change.

The difference between monitoring a training run and launching one shows up in OpenAI's November report. The estimated success rate without human intervention was 79% for delegated monitoring tasks and 35% for launch tasks. Those estimates depend in part on which tasks researchers chose to hand off. In its December 23 update, OpenAI reported 2.83 times as many logged experiments per active experimenter as the 2025 baseline, for the four weeks ending November 22. That tells us how much people ran. How much useful research came out of those runs is a separate question. [OpenAI's research report and December update](https://openai.com/index/research-acceleration-jagged-frontier/)

<!-- Editorial note: Confirm and add the original credit for the three-group sort before publishing. -->

## 2. Shift one task at a time

A script can run a fixed benchmark, a scheduler can start recurring jobs, and a deterministic check can verify the dataset version. I bring in an agent when the next step depends on what happens. If a run fails unexpectedly or I need a new comparison, the agent can choose from the steps I've allowed and use the tools I already have.

When I catch myself giving an agent the same instructions in another conversation, I turn them into a **skill**. The agent can load those instructions the next time it does the task. For a benchmark rerun, that might mean looking up which baseline to use, where the data lives, and what to report.

I put the steps that must run the same way each time in a script. The skill tells the agent when to call it and what to do if a check fails. The script can verify the dataset version, run the benchmark, and record the results. The next run starts with the procedure I already worked out.

{{< article-diagram src="figures/shift-task-path.png" width="960" height="490" alt="The diagram shows three stages. A human leads the task, then an agent runs it with review, then the agent runs it unattended. First, delegate one clear step. Then add checks and prove they work in supervised runs. Failures and changed conditions bring the task back to human review." caption="Figure 3. Delegate one clear step first. Add checks, limits, and an escalation rule before you let it run unattended." >}}

Before I leave a task running on its own, I want to know how the workflow handles a bad run. Here's what I set up and try while I'm still around.

1. **Clear inputs and limits.** Specify the data, the parameters the agent can change, and its budget.
2. **Checks that can reject a bad run.** Confirm the run used the expected inputs. Check that it produced the required metrics or outputs.
3. **A clear response to failure.** Decide when to retry, when to stop, and what evidence to send to a person.
4. **Experience with supervised runs.** Watch the workflow handle normal runs and representative failures before you leave it unattended.

On a benchmark rerun, the agent can give me a score as soon as the command finishes. For an overnight run, I also need the workflow to confirm the benchmark version and configuration. If the output is incomplete, it should mark the run as invalid and keep the log. A low score from a valid experiment can be useful. A score from the wrong benchmark cannot answer my question.

I have to decide what counts as a valid run up front. Once that's in a check, the workflow can catch those mistakes on later runs without waiting for me.

A better check can make me reconsider a task I've kept under review. I'd also bring back human review if the data changed or if the result started informing a decision with bigger consequences. I might be comfortable leaving yesterday's benchmark running overnight and still review every run of a benchmark we introduced that morning.

### Is the automation worth building?

A task that takes ten minutes every day can justify more time automating it than a three-hour task I do once a quarter. Before I build anything, I think about how often I'll use it, how much time I'll spend reviewing each run, and what it'll cost to set up, run, and maintain.

Take a daily task that takes 30 minutes by hand. If I spend five hours automating it and still need five minutes to review each run, I save 25 minutes a run. It takes 12 runs to recover the setup time, before I count maintenance and compute.

If several engineers use the same workflow, a small saving per person can pay for the setup much sooner. I'd want to know who's likely to use it and how often, and who'll maintain it when the inputs change.

## 3. Schedule the work around decisions

Once I know who can do each task, I look for the decisions that are holding up other work. The longest chain of tasks that have to happen in order sets the earliest I can finish. That's the critical path. If a decision of mine starts that chain, I want to make it early.

{{< article-diagram src="figures/dependencies-early-decision.png" width="960" height="330" alt="Tasks 1 and 2 are independent. A human decision at task 3 starts the dependent chain through setup, experiments, and review." caption="Figure 4. Tasks 1 and 2 fit around the main chain. Task 3 starts the chain that ends in a decision." >}}

Say I've got two small tasks, an experiment to design, a run to prepare, and results to review. Clearing the small tasks first feels productive. If it eats the time I need to design the experiment and get it running, I've just pushed the run to tomorrow.

When the experiment is on the critical path, I decide what to test first and start the run while I still have time to catch a setup problem. I can do the other tasks while it runs. If it finishes overnight, I can look at the results in the morning.

{{< article-diagram src="figures/fig4-schedule.gif" still="figures/fig4-schedule.png" width="960" height="420" alt="The original scheduling illustration compares two plans for the same work. In list order the experiment starts on day two and work ends on day three. When the blocking task comes first, the experiment runs overnight and work ends on day two." caption="Figure 5. The same tasks in two orders. In this example, starting the dependent work early moves the finish from day three to day two." >}}

How much time I save depends on the length of the run and when I can get to the results. When I plan the day, I ask what I can start now that would otherwise have to wait for me.

### Protect time to review

Early on, I paid attention to how much I could start. Then I had to open the output the next morning. If every agent gave me raw results, I'd have to work through each run before I could decide anything. The bigger the batch, the more work I'd left for myself.

Say I come back to five benchmark runs. Three used the right setup, one repeated a job, and one used the wrong dataset. I'd want one summary of the three I can compare, with the wrong dataset flagged separately. The workflow can group the duplicate with the original and keep all five logs. I can take it from there and decide whether a follow-up is worth running.

{{< article-diagram src="figures/review-capacity.png" width="960" height="540" alt="Five benchmark runs enter automated checks. Three comparable runs enter one summary, one duplicate job stays with its original, and one run with the wrong dataset is flagged. The human decides whether the evidence justifies a follow-up experiment." caption="Figure 6. Five runs produce one summary and one exception to inspect. I use the checked results to decide what to test next." >}}

When I compare workflows, I care about how long it takes me to reach a decision I trust. I also count how many minutes I spend supervising and reviewing, and how much compute the work uses. Extra runs earn their keep when they help me make a better decision or get there sooner.

## What I do with the time

If a run can carry on overnight, I can finish the same work with fewer interruptions and decide when I'm done for the day.

My favorite use for that time is trying an idea that would usually stay in my notebook. Most research teams have a list of ideas like that. You can imagine how one might pan out, but it's hard to find the time for a full investigation.

Sometimes an existing evaluation is enough to try one change on a small subset. I give the agent that narrow question and a fixed budget. If I get a clear answer from the small run, I can decide whether a full run is worth paying for.

I keep those trials separate from the main work. I only start one if there's spare compute and I have time to look at the result. One question per run keeps that queue from turning into another pile of output to sort through in the morning.

## Make the workflow useful to someone else

Another engineer should be able to tell what goes in, rerun the experiment, and see what passed or failed. They should also know where to take a result the check couldn't resolve. If they can do all that on their own, the setup can save them time too.

When I automate a task, I ask what someone else would need to use it without me nearby. If the answer includes a long explanation of which warnings to ignore, the workflow still depends on my memory. That's where I'd start fixing it.

A reusable evaluation or experiment runner can make the whole team's work easier to check. It gives people a shared way to compare results and frees time for the decisions they need to make together.

## Try it this week

1. List this week's tasks and decide how much human review each one needs.
2. Choose one repeatable part of a task you still do yourself.
3. Define a check that can tell whether the result is usable.
4. Start the dependent work early enough to make use of an unattended run.
5. Reserve time to review the result before you start another batch.

I want to spend more of my day deciding what is worth investigating and understanding what the results tell me. The workflow earns its place when it gives me that time, and when another engineer can use it with the same confidence.
