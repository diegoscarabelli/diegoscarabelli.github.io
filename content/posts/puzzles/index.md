---
date: "2026-12-21"
lastmod: "2026-12-21"
author: "Diego Scarabelli"
title: "Puzzles: Logic Games from Age 4 to Adult"
description: "A free puzzle app with ten levels, from shape games for preschoolers to Mensa-style matrices for adults, inspired by gifted-program tests and math contests."
comments: true
categories:
- education
tags:
- puzzles
- logic
- kids
- javascript
---

<!--more-->

## Why this exists

My four-year-old loves puzzles where you turn a shape in your head, spot the odd one out, or guess what comes next. These are the same kinds of questions you find in gifted-program tests and math contests for young children, and in Mensa-style tests for adults. I started by printing booklets of them, then wanted something that never runs out and grows with him. So I built a puzzle app: one puzzle at a time, at the level you choose, as many as you like.

Play it below, or [open it full screen](/posts/puzzles/app/), which works best on a tablet.

{{< app src="/posts/puzzles/app/" title="Puzzles app" height="760" message="nsl-puzzles-height" >}}

## How to play

1. Pick a puzzle type, or keep "Mix of all types".
2. Pick a level from 1 to 10. Levels 1 to 3 suit ages 4 to 6, levels 4 and 5 ages 7 to 9, levels 6 and 7 ages 10 to 13, levels 8 and 9 teens and adults, and level 10 is for experts.
3. Pick a mode. **Free play** keeps going until you stop, and you can change the type or the level at any question. **Set of 10** locks the settings for a round of ten.
4. Tap an answer, then Check. A wrong answer gives you a hint and another try. After the last try, the app shows the right answer and explains it.

There are no accounts. Your score stays in your own browser, and the reset link on the summary screen clears it.

## What is inside

The puzzles come in seven families:

1. **Shapes in space**: turned shapes, mirror images, paper folding, cube nets, shadows, and pieces that fit together.
2. **Patterns and series**: color patterns, number series and pictures that change step by step.
3. **Grids and rules**: picture grids in the style of [Raven's matrices](https://en.wikipedia.org/wiki/Raven%27s_Progressive_Matrices), number grids and picture analogies.
4. **Odd one out**: find the picture that does not belong, or the one that follows the same rule as a group.
5. **Numbers**: shape equations, balance scales, counting and dice.
6. **Paths and robots**: mazes, robot programs and shortest routes.
7. **Logic**: who stands where from a list of clues, mini sudoku and logic grids.

The ideas come from the question types of the [CogAT](https://www.riversideinsights.com/c/shop-all) and [NNAT](https://www.pearsonassessments.com/store/en/usd/p/100001822.html) ability tests, the [Math Kangaroo](https://mathkangaroo.org/) contest, [Beast Academy](https://beastacademy.com/) puzzles and the [Bebras](https://www.bebras.org/) computational thinking challenge. Every puzzle in the app is new: none is copied from those sources.

## How the puzzles are made

The app has no puzzle bank. Each type is a small program that builds a new puzzle from a random number and the level, so the supply never runs out, and the same number always rebuilds the same puzzle. The level sets the knobs: how big the shape is, how many rules combine, how close the wrong answers are.

Two rules keep the puzzles fair:

1. **Exactly one right answer.** For each type, a solver checks the answer: it unfolds the paper, runs the robot program, or tries every order of the animals. Automated tests build thousands of puzzles at every level and fail if any has zero or two right answers.
2. **Wrong answers come from real mistakes.** A wrong option is the shape flipped instead of turned, the robot that missed its last step, or the series that repeated the last jump. This is also where the hints come from. For the picture grids, the wrong options follow a method from ability-test research, so you can't find the answer by picking the option that looks most like the others.

The app is plain HTML and JavaScript, with no server and no tracking beyond the page counter the rest of this blog uses.

&nbsp;

---
