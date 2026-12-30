---
title: "Your Hours Are the Bottleneck Now"
description: "What my first attempt at autonomous research taught me about delegating work and protecting time for decisions."
author: "Adel Bennaceur"
authorByline: true
date: 2026-12-30
draft: false
ShowToc: true
tags: ["AI agents", "automation", "productivity"]
---

## Introduction

I'm a machine learning engineer. Most of my work is running research experiments. A typical day might start with a question about a model. If I change how I prepare the training data, will it improve the result? I decide what to change, run the experiment, and compare the result with the previous version. Then I decide what to try next.

I use AI agents every day. They write most of my code, help prepare experiments, and take a first pass at analyzing results. I can ask an agent to change a training script or rerun an evaluation, then review what it did. Once that became part of my routine, I started to wonder how much of an experiment could run while I was doing something else.

Imagine I start ten experiments before I finish for the day. The next morning, I have ten results to review. My next experiment still has to wait. I need to check which runs used the right inputs, make sense of the differences, and decide what to try next.

That's what I mean when I say your hours are the bottleneck. When you can run more work in parallel, your time can become the limit on what the team can learn from it. The trouble shows up at both ends of a run. Before it starts, you have to decide what to test. After it finishes, you have to decide what the result means. In between, the workflow can handle more of the execution if you give it a clear objective and a way to check its work.

While trying to automate my research experiments, I came up with a simple framework. I call it **Sort, Shift, and Schedule**. I sort tasks by how much human judgment they need. I shift repeatable steps to agents once I can check the results. I schedule long runs around the decisions that start them and the time I need to review the results.

The first workflow taught me what happens when you try to skip those steps.

## The experiment I had to keep watching

The first time I gave an agent an entire experiment, I expected to check in when it had a result. I wanted to see whether it could carry the work from an initial question through to evidence I could use.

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
- **Unattended execution.** The agent runs a fixed benchmark, sweeps a defined set of parameters, or generates a standard report. The workflow checks the result and tells me about failures that need attention.

The matrix has four cells because human involvement takes different forms. For an open research question, an agent can help me explore while I make the decision. For a migration, a check may be easy to run, but I still want a person to approve the change. Both arrangements reserve a specific decision for a person.

This distinction also appears in OpenAI's November 2026 report on its research organization. OpenAI estimated that agents succeeded without human intervention on 79% of delegated training monitoring tasks and 35% of training launch tasks. Across its internal data, estimated success on tasks that would take a person two to four hours rose from 23% to 46%. OpenAI notes that researchers may have changed which tasks they delegated during that period. The numbers give me a reason to test what I can delegate within my own workflow. [OpenAI's November research report](https://openai.com/index/research-acceleration-jagged-frontier/)

<!-- Editorial note: Confirm and add the original credit for the three-group sort before publishing. -->

## 2. Shift one task at a time

When a task needs too much supervision, I look for one piece with a clear result. Suppose I want to find out why an evaluation score fell. The whole investigation may require judgment about the data, the model, and the metric. But I can ask an agent to rerun the reference configuration and show which settings or inputs differ. I can inspect that evidence while I decide which explanation to test first.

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

### One benchmark, three stages

Suppose a team sees a drop in its benchmark score after it changes how it prepares training data. The first question needs a person. Is the drop large enough to investigate? Does it appear across the whole benchmark or in one group of examples? Before I delegate a run, I would choose the comparison that could tell me whether the data change deserves another look.

For the first attempt, I would ask the agent to prepare the baseline and confirm which inputs each run uses. I would review the configuration before starting the experiment. If the agent used a cached dataset from another run, I would correct that choice and add a check for the dataset version. The next person should be able to see the mismatch in the report without reading a full log.

After several supervised runs, I could let that same comparison run unattended. I would give it the approved configurations and a fixed compute budget. If a check failed, the workflow would stop and show me the mismatch. If both runs passed, it would report their scores, the difference, and where to find the underlying results.

I would still decide what the difference means. If one group of examples accounted for most of the drop, I might ask for a narrower experiment. If the difference stayed within the range I normally see across reruns, I might stop. The workflow can give me the evidence for that choice by morning. During the first version of my research workflow, I would have spent part of the evening gathering that evidence myself.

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

My first attempt at autonomous research gave me a new job watching experiments. The second gave me time to think about what they meant. That is the difference I look for now. When I can open a result in the morning and decide what to do next, the workflow is doing the work I meant to delegate.
