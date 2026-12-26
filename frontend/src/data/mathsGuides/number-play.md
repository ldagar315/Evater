## "Divisible by 6" is not a new rule to memorise

Ask whether 4,812 is divisible by 6 and most students start a long division. There is a shorter route: it is even, so it passes 2, and its digits add to 4 + 8 + 1 + 2 = 15, which is a multiple of 3, so it passes 3. Passing both means it passes 6. No division needed.

Almost every "rule" in this chapter is a consequence of place value, and once you see why a test works you stop needing to remember it as a separate fact. That is what this guide is for.

This guide covers **Ganita Prakash Part I, Chapter 5: Number Play**. Every example is original Evater material.

## Writing a multiple as algebra

A multiple of 5 is 5n for some whole number n. That single line explains the last-digit rule: 5n always ends in 0 or 5, because multiplying by 5 either completes a ten or lands on the half.

A number one more than a multiple of 5 is 5n + 1. Its last digit is 1 or 6, and it leaves remainder 1 when divided by 5. A number that is 2 more than a multiple of 7 is 7n + 2.

The point of writing it this way is that the letter covers every case at once. Checking the numbers 5, 10, 15 and 20 tells you about four numbers; writing 5n tells you about all of them.

## Why the digit-sum test works

Ten leaves remainder 1 when divided by 3, and also when divided by 9. That is the whole secret.

Take 472. It means 4 hundreds, 7 tens and 2 ones, which is 4 × 100 + 7 × 10 + 2. Since 100 = 99 + 1 and 10 = 9 + 1, you can rewrite it as 4 × 99 + 7 × 9 + (4 + 7 + 2). The first two pieces are multiples of 9, so they are also multiples of 3. Whether the number divides by 3 or 9 therefore depends entirely on 4 + 7 + 2 = 13. Thirteen is not a multiple of 3 or of 9, so neither is 472.

The same reasoning gives the other tests:

- **2:** the number is 10k plus its last digit, and 10k is always even, so only the last digit decides.
- **5:** the same argument, and only a last digit of 0 or 5 survives.
- **4:** 100 is a multiple of 4, so only the last two digits matter. 3,516 ends in 16, which is divisible by 4.
- **8:** 1,000 is a multiple of 8, so only the last three digits matter.
- **11:** ten leaves remainder -1 when divided by 11, so the alternating sum of the digits decides. For 4,829: 4 - 8 + 2 - 9 = -11, which is a multiple of 11, so 4,829 is too.

## Combining tests correctly

Divisible by 6 means divisible by 2 and by 3, because 6 = 2 × 3 and those two share no factor.

Divisible by 12 means divisible by 3 and by 4, not by 2 and by 6. Both statements look reasonable and only one works: a number divisible by 2 and by 6 is simply even and divisible by 6, which does not force divisibility by 4. The number 18 passes 2 and 6 but not 4, so 18 is not divisible by 12.

The rule is that the two conditions must together cover the prime factors of the target, with nothing missing. For 15 use 3 and 5. For 18 use 2 and 9. For 24 use 3 and 8, not 4 and 6, because 4 and 6 share a factor of 2 and together they only guarantee 12.

## Primes, factors, and the two averages

A prime has exactly two factors, 1 and itself. That makes 2 the only even prime, and it makes 1 not prime at all, because 1 has only one factor.

Prime factorisation breaks a number into primes multiplied together: 84 = 2 × 2 × 3 × 7. From that list you can read off both the highest common factor and the lowest common multiple without listing anything.

The HCF takes the smallest power of each shared prime. The LCM takes the largest power of every prime that appears. For 84 and 120, the factorisations are 2² × 3 × 7 and 2³ × 3 × 5, so the HCF is 2² × 3 = 12 and the LCM is 2³ × 3 × 5 × 7 = 840.

A standard question hides the LCM inside a real situation. Two bells ring every 8 minutes and every 12 minutes. They ring together again after the LCM of 8 and 12, which is 24 minutes, not the product 96. The product is only the LCM when the two numbers share no factor.

## Digits in disguise

A two-digit number with tens digit a and ones digit b is 10a + b, not ab. Writing it correctly turns a puzzle into an equation.

A number whose digits add to 9 and whose tens digit is twice its ones digit: b + 2b = 9 gives b = 3, a = 6, so the number is 63. Check: 6 + 3 = 9, and 6 is twice 3.

The same algebra handles reversing digits. The number and its reverse differ by 9(a - b), which is why the difference between a two-digit number and its reverse is always a multiple of 9.

## Consecutive numbers and parity

Two consecutive whole numbers are n and n + 1. One of them is even and one is odd, so their product n(n + 1) is always even, and their sum 2n + 1 is always odd.

Two consecutive even numbers are 2n and 2n + 2. Their sum is 4n + 2, which is even but not a multiple of 4, and that is why the sum of two consecutive even numbers is never divisible by 4.

These are the answers to "explain why" questions, and explaining is different from testing. Showing that 3 × 4 = 12 is even proves nothing about 7 × 8; the letter n does.

## Remainders written as algebra

Any number divided by 5 can be written 5q + r where r is 0, 1, 2, 3 or 4. That single form answers questions about remainders without a single division.

A number leaves remainder 3 when divided by 5 and remainder 1 when divided by 4. Try the numbers 5q + 3 and test them against 4: q = 0 gives 3, no; q = 1 gives 8, yes. So 8 works, and so does 28, and so on, every 20 apart, because 20 is the LCM of 5 and 4.

## Six checks before you leave

1. Test a four-digit number for 3, 4, 9 and 11 without dividing.
2. Explain why the digit-sum test works, starting from 10 = 9 + 1.
3. Say why divisible by 12 needs 3 and 4, and show a number that passes 2 and 6 but fails 12.
4. Find an HCF and an LCM from prime factorisations, then use the LCM in a bells question.
5. Write a two-digit number as 10a + b and use it to solve a digit puzzle.
6. Prove that the product of two consecutive numbers is even, using n.

**Answer check:** 1) 4,812: divisible by 3 because the digits sum to 15, not by 9 for the same reason, divisible by 4 because 12 is, and not by 11 because 4 - 8 + 1 - 2 = -5. 2) Every power of ten leaves remainder 1 when divided by 3 or 9, so only the digits decide. 3) 18 passes 2 and 6 but fails 4, so it fails 12; 12 needs 3 and 4 together. 4) HCF 12 and LCM 840 for 84 and 120; the bells ring together after 24 minutes. 5) 10a + b, which gives 63 for the worked puzzle. 6) One of n and n + 1 is even, so their product is even.

If any of those six makes you pause, reread that section before attempting the paper.

## Try the visual model and then practise

The interactive model below builds numbers from their digits and shows what changes when you move a digit from the ones place to the tens place. It makes the place-value argument behind every test visible.

Then attempt the chapter paper, which covers divisibility, factorisation, HCF and LCM, digit puzzles and parity reasoning in one sitting. [Open the Evater chapter chooser](/practice), choose Mathematics and look for Number Play. Evater is free to try. This guide does not certify the chapter's complete question content or a start-to-result test journey, and it does not invent a direct concept ID.

## Source and scope

Concept reference: NCERT Class 8 Mathematics, Ganita Prakash, Part I, Chapter 5: Number Play. The examples, numbers and explanations here are original Evater material. This is a study guide, not an official NCERT document, and nothing in it is a copied exercise answer or marking scheme.

## Watch, understand and practise

Pick one topic. Use the video where shown, read the short explanation, then try the question before checking your answer. These seven topics are a starting point; use your textbook for the rest of the chapter.

### 1. Multiples and algebraic descriptions

#### Watch: Use algebra to describe multiples

Marcus Smith

[Open the video](https://www.youtube.com/watch?v=nCq3rxCG2MA)

In the video, x is the middle integer of five consecutive integers, whose sum is 5x. This sum is divisible by 15 exactly when x is divisible by 3. Use the same integer-times-divisor idea below: 7a and 7b are multiples of 7 when a and b are integers, and 7a + 7b = 7(a + b). The video uses five consecutive integers, not this two-multiples example. A multiple sum does not force each addend to be a multiple.

#### Understand it

A multiple of 7 can be written as 7a, where a is an integer. For any two integers a and b, 7a + 7b = 7(a + b). The bracket is still an integer, so the sum is a multiple of 7. For example, 14 + 35 = 49 follows this rule, but the letters explain why it works for every pair, including negative multiples.

Do not reverse the claim. A sum can be a multiple of 7 even if neither addend is: 2 + 5 = 7. When numbers are described as a multiple plus an extra amount, group the multiples and the extras separately. Check what the extras add to before deciding whether the whole sum is divisible by 7.

#### Try it yourself

For integers p and q, must (7p + 3) + (7q + 4) be a multiple of 7? Show the factor of 7. Are the two addends themselves multiples of 7? Use p = 2 and q = 3 to check your reasoning with numbers.

**Check:** The sum is 7p + 7q + 7 = 7(p + q + 1), so it is always a multiple of 7. Neither addend is a multiple of 7: they leave remainders 3 and 4. With p = 2 and q = 3, the addends are 17 and 25 and the sum is 42. This also shows why a multiple sum does not force each addend to be a multiple.

### 2. Divisibility tests

#### Watch: Divisibility Shortcuts: 1, 2, and 3

Professor Cunningham

[Open the video](https://www.youtube.com/watch?v=WC2puADmICM)

#### Understand it

In decimal notation, 10 = 9 + 1, 100 = 99 + 1 and 1,000 = 999 + 1. Each place value is one more than a multiple of 9. For 738, write 7 × 100 + 3 × 10 + 8 = 7 × 99 + 3 × 9 + (7 + 3 + 8). The first two terms are multiples of 9. The remaining digit sum is 18, so 738 is divisible by 9. The same reasoning also works for divisibility by 3, since multiples of 9 are multiples of 3.

For divisibility by 4, use a different place-value fact: every complete hundred is divisible by 4, so only the last two digits matter. A number divisible by 9 need not be divisible by 4. When both conditions are requested, check both rather than treating one test as enough.

#### Try it yourself

In the four-digit number 58d2, d is one decimal digit from 0 to 9. Find every possible value of d that makes the number divisible by both 9 and 4. Explain each test, then check by division.

**Check:** The digit sum is 5 + 8 + d + 2 = 15 + d. It ranges from 15 to 24, so the only possible multiple of 9 is 18, giving d = 3. The last two digits are then 32, divisible by 4. Thus the unique number is 5,832; 5,832 ÷ 9 = 648 and 5,832 ÷ 4 = 1,458. Both conditions hold.

### 3. Combined divisibility conditions

#### Watch: Least common multiple

Khan Academy

[Open the video](https://www.youtube.com/watch?v=znmPfDfsir8)

#### Understand it

To satisfy two divisibility conditions, a number must contain all the prime factors required by each divisor. For 6 = 2 × 3 and 8 = 2³, the least common multiple needs three factors of 2 and one of 3: 2³ × 3 = 24. It is the smallest positive number divisible by both. We do not need four factors of 2, because the three already meet the requirement for 6 as well as 8.

Use the highest required power of each prime, not the product of the two divisors by default. Multiplying the divisors gives a common multiple, but it can count shared factors twice and miss a smaller one. Any number divisible by both divisors is divisible by their least common multiple.

#### Try it yourself

A number is divisible by both 12 and 18. Must it be divisible by 216? Find the smallest positive number satisfying the two given conditions and use prime factors to explain your answer.

**Check:** No. Since 12 = 2² × 3 and 18 = 2 × 3², their least common multiple is 2² × 3² = 36. The number 36 is divisible by both 12 and 18 but not by 216, so it disproves the claim. Every number satisfying both conditions is a multiple of 36, not necessarily a multiple of 216. The product 12 × 18 = 216 is a common multiple, but it is not the least one.

### 4. Digits in disguise

#### Watch: Use place value before solving a letter-digit puzzle

Khan Academy India - English

[Open the video](https://www.youtube.com/watch?v=_dT97MUYuzs)

Start with the expanded-form examples: 832 = 800 + 30 + 2, and 704 has zero tens. Then use the same place-value idea for letters: AB means 10A + B, not A multiplied by B. The video is a place-value primer, not a solution to the puzzles below. Keep each puzzle's stated digit rules and test every condition; finding one assignment does not prove it is the only one.

#### Understand it

In a letter-digit puzzle, the same letter keeps the same digit, different letters use different digits, and the first digit of a multi-digit number cannot be zero. For AB + BA = 99, write AB as 10A + B, not A multiplied by B. The sum is 11(A + B), so A + B = 9. More than one pair can work; the equation alone does not force a unique answer.

For example, A = 2, B = 7 gives 27 + 72 = 99; A = 4, B = 5 gives 45 + 54 = 99. Neither letter can be zero here because both AB and BA must be two-digit numbers. An extra condition can narrow the choices, but do not assume it leaves exactly one. First turn the digit notation into place values, then test every stated condition.

#### Try it yourself

Use the same digit rules for AB + BA = 121. This time A is even and A < B. Find every assignment, not just one. A learner says these extra conditions must make the answer unique. Is that justified?

**Check:** 11(A + B) = 121 gives A + B = 11. Both digits are nonzero, different and at most 9. With A even and smaller than B, the only possibilities are A = 2, B = 9 and A = 4, B = 7: 29 + 92 = 121 and 47 + 74 = 121. Trying A = 6 or 8 makes B smaller than A; A = 0 is forbidden and would require B = 11 anyway. There are two assignments, so the uniqueness claim fails.

### 5. Consecutive numbers and parity

#### Watch: Use algebra to explain odd and even

A Level Maths Tutor | John Armstrong

[Open the video](https://www.youtube.com/watch?v=D0CkdFSWLOA)

Use 2k for an even integer and 2k + 1 for an odd integer, with k an integer. The video uses these forms to explain the parity of squares. Then return to consecutive numbers below: a general expression explains every case, while checking a few examples does not prove the claim. When signs change, compare parity rather than assuming the totals stay equal.

#### Understand it

Four consecutive integers contain two odd and two even numbers. Their sum is even. Algebra makes the scope clear: n + (n + 1) + (n + 2) + (n + 3) = 4n + 6, which is twice 2n + 3. Replacing a +n term with -n changes the result by -2n, an even number, so changing plus and minus signs does not change that parity. You can explain every sign choice without calculating each one.

For example, 23 - 24 + 25 - 26 is even before it is evaluated; its value is -2. Negative integers can be even too. The parity argument does not say every sign choice has the same value. Nor does a result about four consecutive integers automatically apply to a different number of terms.

#### Try it yourself

Take five consecutive whole numbers n, n + 1, n + 2, n + 3 and n + 4. Put either a plus or a minus sign before each term. A learner says every resulting total must be even, as it was for four consecutive numbers. Decide in terms of n without listing all sign choices. Could any choice for 7, 8, 9, 10 and 11 give zero?

**Check:** With all plus signs the sum is 5n + 10, which has the same parity as n. Flipping any sign changes the total by an even number, so every choice stays even when n is even and odd when n is odd. The learner's always-even rule is false. For 7 through 11, n = 7 is odd, so every signed total is odd. Zero is even, so no sign choice can give zero.

### 6. Remainders as algebra

#### Watch: See complete groups and remainders

Khan Academy

[Open the video](https://www.youtube.com/watch?v=P1qyjdh_sIw)

Start with complete equal groups and the amount left over. In 8 ÷ 3, two complete groups of 3 leave 2, so 8 = 3 × 2 + 2. With a positive whole-number divisor, the remainder must be at least zero and smaller than the divisor. Then use the letters below for unknown complete groups, and reduce any leftover amount again if it can form another full group. The video is a grouping primer; use the algebra below to reason about unknown numbers.

#### Understand it

A whole number that leaves remainder 5 when divided by 7 can be written 7a + 5, where a is a whole number. Another with remainder 4 is 7b + 4. Their sum is 7(a + b) + 9 = 7(a + b + 1) + 2. The remainder is 2, not 9: a remainder after division by 7 must be smaller than 7. For example, 47 + 25 = 72 = 7 × 10 + 2.

The letters hold the unknown complete groups of 7. You do not need to know those groups to reason about the leftover amount. For a product, expand the expressions: every term containing a factor of 7 makes complete groups. Reduce what remains to a number from 0 to 6. Adding remainders and multiplying remainders are different operations; neither permits a final remainder of 7 or more.

#### Try it yourself

A whole number N leaves remainder 6 when divided by 7. Without knowing N, decide whether N + 1 is divisible by 7 and find the remainder of N². A learner says the square must leave remainder 36. Explain the correction and check one possible value of N.

**Check:** Write N = 7k + 6. Then N + 1 = 7(k + 1), so it is divisible by 7. Also N² = 49k² + 84k + 36 = 7(7k² + 12k + 5) + 1. The remainder is 1, not 36: the 36 contains five complete groups of 7 and one left over. For N = 13, N + 1 = 14 and N² = 169 = 7 × 24 + 1. N itself is not divisible by 7; its given remainder is 6.

### 7. Digital roots: a check, not a proof

#### Watch: Digital roots and a missing-digit trick

Jefferson Lab

[Open the video](https://www.youtube.com/watch?v=dTXMhOGI9Z8)

Use two different rearrangements of the same digits and subtract the smaller number from the larger. Explain why the trick rules out crossing out zero. Then connect the repeated digit-summing to the arithmetic check below: a successful trick is not proof that another calculation is correct.

#### Understand it

For a positive whole number, repeatedly add its decimal digits until one digit remains. This is its digital root. A multiple of 9 has digital root 9, not 0. To check a product, multiply the two factors' digital roots and reduce that result to one digit too. Compare it with the proposed answer's digital root.

For example, 46 and 28 each have digital root 1, so their product should have digital root 1. A proposed answer of 1,297 passes that test, but multiplication gives 1,288 instead. Both answers have digital root 1 because they differ by 9. Digital roots can expose some arithmetic mistakes, but two different numbers can have the same digital root. Passing the check does not prove a calculation is right.

#### Try it yourself

Two learners give 897 and 898 as answers to 37 × 24. Which answer can you reject using digital roots alone? Does the other answer become certified correct? Multiply to settle the result and explain any error the root check misses.

**Check:** 37 has digital root 1 and 24 has digital root 6, so the product must have digital root 6. For 897, 8 + 9 + 7 = 24 and 2 + 4 = 6, so that answer passes. For 898, the digit sum is 25 and its digital root is 7, so it can be rejected. Actual multiplication gives 37 × 24 = 888, whose digital root is also 6. Thus both proposed answers are wrong: 897 passes because it differs from 888 by 9. Passing is not the same as proving.

### Your five-minute revision

Choose one idea you can now explain and one you still find tricky. Draw a diagram or work an example from memory. Compare with the lesson and fix the step you missed, then retry it tomorrow.

[Try an Evater sample paper](/papers/) and choose questions that match what you have practised.
