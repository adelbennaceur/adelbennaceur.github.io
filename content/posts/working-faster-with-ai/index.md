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

I'm a machine learning engineer, and I use AI agents every day. They write most of my code and help turn research questions into experiments. Letting them run an entire experiment seemed like a natural next step.

**As AI makes execution increasingly scalable, the engineer's responsibility shifts toward defining the right problems and designing reliable systems of delegation. Human judgment belongs where it creates the most value.**

That experience led me to a simple framework I call **Sort, Shift, and Schedule**. Sort work by the judgment it needs. Shift repeatable steps toward autonomy once you can check their results. Schedule around the decisions that let other work proceed.

The first version gave me more work. I gave the agents an open research question and enough freedom to pursue it. They chased dead ends. I had to decide whether to let each run continue, change direction, or stop. I was still making the decisions I expected to delegate, and now I had to follow the agent's work closely enough to make them.

The second version started with a smaller question. I narrowed the search space so the agent could try only the changes I wanted to compare. Then I built tooling that checked whether a run met its objective. Those two changes meant that many runs could continue without me. I could start them before I finished for the day and read the results the next morning.

That changed the shape of my week. During supervised runs, my hours and the agent's hours overlapped. Some of that time was useful, but I still had to be there. After the redesign, more of the execution could happen while I was doing something else or sleeping. I still chose the questions and interpreted the findings. I could do that work at the points where it mattered.

{{< article-diagram src="figures/hours-before-after.png" width="960" height="460" alt="Before the redesign, I spent time watching and correcting the agent during the experiment. After the redesign, I set up the experiment and reviewed its result while the agent ran in between without routine supervision." caption="Figure 1. Before, I had to keep watching the run. After, I could define the experiment up front and return to review the result." >}}

I started asking a different question. Which of my hours actually needed me?

## 1. Sort the work

A task can be hard for a person and still be straightforward to delegate. A parameter sweep may take hours. If I can check the data, the configuration, and the result of each run, the agent can handle most of that time. A small production change may take minutes and still need someone to approve it. The cost of a mistake is higher, even when the change is easy to describe.

I start with two questions. **How reliably can I tell whether the task succeeded? What happens if I am wrong about that?** I ask both questions before I decide where the task belongs.

{{< article-diagram src="figures/sort-delegation.png" width="960" height="510" alt="A matrix compares ease of verification with cost of failure. Low-cost work can use agent assistance or run unattended. High-cost work needs a human decision or an approval step." caption="Figure 2. The ease of verification and the cost of failure determine how much of a task I delegate." >}}

I use three groups in practice.

- **Human-led.** I decide which question to investigate, which evidence would change my mind, and what a surprising result means. An agent can collect related work or suggest explanations. I own the judgment.
- **Agent with human review.** An agent drafts training code, prepares an analysis, or makes a change in a controlled environment. I inspect the evidence or approve an action before it has consequences.
- **Unattended execution.** The workflow runs a fixed benchmark, sweeps a defined set of parameters, or generates a standard report. The workflow checks the result and tells me about failures that need attention.

The matrix has four cells because human involvement takes different forms. For an open research question, an agent can help me explore while I make the decision. For a migration, a check may be easy to run, but I still want a person to approve the change. Both arrangements reserve a specific decision for a person.

OpenAI's November report estimated success without human intervention at 79% for delegated training monitoring tasks and 35% for training launch tasks. Researchers' choices about what to delegate can affect those estimates. Its December 23 update reports 2.83 times as many logged experiments per active experimenter as the 2025 baseline. That figure covers the four weeks ending November 22. Experiment volume alone cannot establish how much useful research those runs produced. [OpenAI's research report and December update](https://openai.com/index/research-acceleration-jagged-frontier/)

<!-- Editorial note: Confirm and add the original credit for the three-group sort before publishing. -->

## 2. Shift one task at a time

A fixed benchmark can run predictably in a script. A scheduler can start recurring jobs, and deterministic checks can verify dataset versions. I use an agent when adaptation helps, such as investigating an unexpected failure or preparing a new comparison within explicit limits. The agent can choose a permitted next step and call the existing tools.

When I find myself giving an agent the same instructions in more than one conversation, I turn the workflow into a **skill**. A skill is a set of instructions the agent can load when it needs to do that task again. For a benchmark rerun, the skill can tell the agent which baseline to use, where to find the data, and what to report.

I put the steps that must run the same way each time in a script. The skill can tell the agent when to run it and what to do if a check fails. The script can verify the dataset version, run the benchmark, and record the results. That way, the next run starts with the procedure I already worked out.

{{< article-diagram src="figures/shift-task-path.png" width="960" height="490" alt="The diagram shows three stages. A human leads the task, then an agent runs it with review, then the agent runs it unattended. First, delegate one clear step. Then add checks and prove they work in supervised runs. Failures and changed conditions bring the task back to human review." caption="Figure 3. Delegate one clear step first. Add checks, limits, and an escalation rule before you let it run unattended." >}}

I look for four things before I remove routine human review.

1. **Clear inputs and limits.** Specify the data, the parameters the agent can change, and its budget.
2. **Checks that can reject a bad run.** Confirm the run used the expected inputs. Check that it produced the required metrics or outputs.
3. **A clear response to failure.** Decide when to retry, when to stop, and what evidence to send to a person.
4. **Experience with supervised runs.** Watch the workflow handle normal runs and representative failures before you leave it unattended.

Consider a benchmark rerun. An agent can run the command and give me a score. Before I let it run overnight, I want it to confirm the benchmark version and the configuration. If the output is incomplete, I want the workflow to mark the run as invalid and preserve the log. A low score from a valid experiment can be useful. A score from the wrong benchmark cannot answer my question.

That is the practical difference between asking an agent to be careful and designing a workflow that can detect common mistakes. There is still judgment in deciding what a valid run looks like. I spend that time up front, then reuse the checks.

The classification can change in either direction. I might revisit a task when a better check becomes available. I might restore human review when the data changes or the result starts informing a more consequential decision. Unattended execution applies to a particular workflow under particular conditions.

### Is the automation worth building?

Before investing in a workflow, I consider how often I will use it and how much attention each run will still need. Setup time, maintenance, compute, and review all count. A task that takes ten minutes every day can justify more effort than a three-hour task I do once a quarter.

Suppose a daily task takes 30 minutes manually. Building the automation takes five hours, and each automated run still needs five minutes of review. The saving is 25 minutes per run, so the initial investment pays back after 12 executions. That estimate excludes maintenance and compute costs.

Frequency changes when several engineers share the workflow. A setup that saves little time for one person may repay its cost quickly across a team. I want to know who will use it, how often, and who will maintain it when the inputs change.

## 3. Schedule the work around decisions

Once I know who can do each task, I look at the order. Some work can happen any time. Other work cannot start until a person makes a decision. I want to find the decision that starts the longest chain of dependent work. That chain sets my earliest finish time. It is the critical path.

{{< article-diagram src="figures/dependencies-early-decision.png" width="960" height="330" alt="Tasks 1 and 2 are independent. A human decision at task 3 starts the dependent chain through setup, experiments, and review." caption="Figure 4. Tasks 1 and 2 fit around the main chain. Task 3 starts the chain that ends in a decision." >}}

Imagine I have two small tasks, an experiment to design, a run to prepare, and results to review. I can start the day by clearing the small tasks. It feels productive. But if that uses the time I need to define the experiment and prepare the run, the experiment waits until tomorrow.

When the experiment is on the critical path, I start by deciding what it needs to test. Then I prepare the run and start it while there is still time to notice a setup problem. The independent tasks can fit around the run. If the experiment finishes overnight, I can inspect its results the next morning.

{{< article-diagram src="figures/fig4-schedule.gif" still="figures/fig4-schedule.png" width="960" height="420" alt="The original scheduling illustration compares two plans for the same work. In list order the experiment starts on day two and work ends on day three. When the blocking task comes first, the experiment runs overnight and work ends on day two." caption="Figure 5. The same tasks in two orders. In this example, starting the dependent work early moves the finish from day three to day two." >}}

The diagram uses a simple example. The result depends on how long the run takes and when I can review it. The useful question is what I can start now that would otherwise wait for me later.

### Protect time to review

Early on, I thought mostly about how much work I could start. The next morning exposed the other limit. If every agent gave me raw output, I still had to understand each run before I could make a decision. A larger batch could leave me with a longer review queue.

Suppose I wake up to five benchmark runs. Three used the right setup, one repeated a job, and one used the wrong dataset. I want one summary of the three comparable runs and a clear flag on the run I cannot use. The workflow can group the duplicate with the original and keep all five logs. I can then decide whether the evidence justifies a follow-up experiment.

{{< article-diagram src="figures/review-capacity.png" width="960" height="540" alt="Five benchmark runs enter automated checks. Three comparable runs enter one summary, one duplicate job stays with its original, and one run with the wrong dataset is flagged. The human decides whether the evidence justifies a follow-up experiment." caption="Figure 6. Five runs produce one summary and one exception to inspect. I use the checked results to decide what to test next." >}}

I look at how long it takes to reach a decision I trust. If I am comparing two workflows, I also look at how many minutes I spend supervising and reviewing, and how much compute the work uses. More runs are useful when they help me make a better decision or reach it sooner.

## What I do with the time

Some of the benefit is simple. I can finish the same work with fewer interruptions. I can keep my own working hours where I want them. A system that runs overnight gives me that choice.

The part I enjoy most is testing an idea that would usually stay in a notebook. Most research teams have a list of those ideas. You can imagine the result, and you know something might be there. There is rarely enough time to justify a full investigation.

A bounded trial changes that decision. I can give the agent a narrow question, a fixed budget, and an existing evaluation. I might ask whether one change improves a result on a small subset before I commit to a full run. If the trial gives a clear answer, I can decide whether the next step is worth the cost.

I keep those trials separate from the main work. A speculative run should use spare compute and the review time I can actually give it. I want each run to answer one question. Otherwise, the exploration queue becomes another list of things I have to sort through in the morning.

## Make the workflow useful to someone else

The same setup can save time for another engineer if they can run it and understand the result. That requires clear inputs, a reliable way to rerun the experiment, and a record of what passed or failed. It also requires a place for the cases where the check cannot make a decision.

When I automate a task, I now ask what someone else would need to use it without having me nearby. If the answer includes a long explanation of which warnings to ignore, the workflow still depends on my memory. That is a clue about where I can improve it.

A reusable evaluation or experiment runner can make the whole team's work easier to check. It gives people a shared way to compare results and frees time for the decisions they need to make together.

## Try it this week

1. List this week's tasks and decide how much human review each one needs.
2. Choose one repeatable part of a task you still do yourself.
3. Define a check that can tell whether the result is usable.
4. Start the dependent work early enough to make use of an unattended run.
5. Reserve time to review the result before you start another batch.

I want to spend more of my day deciding what is worth investigating and understanding what the results tell me. The workflow earns its place when it gives me that time, and when another engineer can use it with the same confidence.
