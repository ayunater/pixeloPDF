# Ground truth check

> **Historical record:** this check was made on the earlier eight-document corpus, which included
> the four OSTEP chapters removed in v1.0.2 along with their 11 questions and derived index
> files. The current corpus has four documents and `data/questions.jsonl` has 18 questions
> (13 answerable, 5 refusal). The pages and notes below are kept as originally recorded.

Every expected page below was opened in the PDF on 17 Dec 2026, before the question was
scored. The images column says whether the page carries a figure, which is what makes a
figure question scorable at all; the chars column is the extracted text the text stage
actually had for that page.

| Question | Tag | Page | Images | Chars | What on the page answers it |
| --- | --- | --- | --- | --- | --- |
| q01 What is a process? | definition | `ostep-cpu-intro` p1 | 0 | 2074 | p1 gives the definition (a running program); p10's key-terms aside restates it. |
| q01 (same question) | definition | `ostep-cpu-intro` p10 | 0 | 1204 | second accepted page, same evidence |
| q02 What is a thread? | definition | `ostep-threads-intro` p1 | 0 | 2334 | p1 defines a thread as like a process but sharing the address space. |
| q03 What is a protocol? | definition | `cn-systems-approach` p27 | 1 | 3452 | p27 defines protocols as the abstract objects making up the layers. |
| q04 What is a page table? | definition | `ostep-vm-paging` p3 | 0 | 2881 | p3 defines it; p6's data-structure aside repeats the definition. |
| q04 (same question) | definition | `ostep-vm-paging` p6 | 0 | 3261 | second accepted page, same evidence |
| q05 What does the operating system do to get a program running? | procedure | `ostep-cpu-intro` p4 | 0 | 2053 | p4 introduces loading and Figure 4.1; p5 lists stack, heap and I/O setup. |
| q05 (same question) | procedure | `ostep-cpu-intro` p5 | 0 | 3414 | second accepted page, same evidence |
| q06 Why does the operating system save registers when switching processes? | mechanism | `ostep-cpu-intro` p8 | 0 | 1942 | p8's xv6 aside: registers are saved when a process stops and restored when it restarts. |
| q07 Which registers set the output level of a GPIO pin? | table | `rp2040-datasheet` p30 | 0 | 2932 | p30: GPIO_OUT and GPIO_HI_OUT set the output level high or low. |
| q08 What are the seven layers of the OSI model? | figure | `cn-systems-approach` p32 | 1 | 210 | p33 names application, presentation, session, transport, network and data link; p32 is Figure 1.13 with the full stack, and the physical layer is only implied. |
| q08 (same question) | figure | `cn-systems-approach` p33 | 1 | 3065 | second accepted page, same evidence |
| q09 What transitions are possible between process states? | figure | `ostep-cpu-intro` p6 | 0 | 2039 | p6 holds Figure 4.2 and the blocked-state definition, with the transition prose. |
| q10 What is the difference between fork and exec? | compare | `ostep-cpu-api` p11 | 0 | 1714 | p11's key API terms: fork creates a copy, exec replaces the program image. |
| q11 How are components connected in a series circuit versus a parallel circuit? | compare | `liec-dc` p142 | 0 | 1765 | p142: series end-to-end (one path), parallel across two sets of common points. |
| q12 What is the difference between TCP and UDP? | compare | `cn-systems-approach` p34 | 1 | 3297 | p34: TCP is a reliable byte stream, UDP an unreliable datagram channel. |
| q13 How does paging translate a virtual address into a physical address? | mechanism | `ostep-vm-paging` p4 | 0 | 1758 | p4 splits the address into VPN and offset and works the example; p5 finishes it. |
| q13 (same question) | mechanism | `ostep-vm-paging` p5 | 0 | 2691 | second accepted page, same evidence |
| q16 What is a race condition? | definition | `ostep-threads-intro` p10 | 0 | 2599 | p10 defines it after the shared-counter example; p13 lists it among the key concurrency terms. |
| q16 (same question) | definition | `ostep-threads-intro` p13 | 0 | 3097 | second accepted page, same evidence |
| q17 What is a linear page table? | definition | `ostep-vm-paging` p6 | 0 | 3261 | p6: an array indexed by the VPN, whose PTE gives the physical frame number. |
| q18 What does the wait() system call do? | procedure | `ostep-cpu-api` p4 | 0 | 2658 | p4 opens section 5.2 on wait(), used by a parent to wait for a child to finish. |
| q19 How do the two NOR gates in an S-R latch store one bit? | mechanism | `liec-digital` p312 | 0 | 1796 | p312: each output feeds back to the other input; S=1,R=0 sets Q=1, R=1,S=0 resets, S=R=0 holds the previous state. |
| q20 Which input combination is invalid for an S-R latch? | table | `liec-digital` p312 | 0 | 1796 | p312's truth table: S=R=1 drives both Q and not-Q to 0, called the invalid or illegal state. |
| q21 How does TCP establish a connection? | procedure | `cn-systems-approach` p242 | 1 | 2571 | p242 names the three-way handshake and Figure 5.6; p243 walks SYN, SYN-ACK with Ack=y+1, then ACK. |
| q21 (same question) | procedure | `cn-systems-approach` p243 | 0 | 4053 | second accepted page, same evidence |
| q22 What states does a TCP connection pass through while it is opened and closed? | figure | `cn-systems-approach` p244 | 1 | 215 | p244 holds Figure 5.7, the state-transition diagram; p243 introduces the states for opening and closing. |
| q22 (same question) | figure | `cn-systems-approach` p243 | 0 | 4053 | second accepted page, same evidence |
| q23 What is a hardware spinlock? | definition | `rp2040-datasheet` p31 | 0 | 3613 | p31: 32 one-bit spinlocks for mutually-exclusive access; p43: a read claims the lock, any write releases it. |
| q23 (same question) | definition | `rp2040-datasheet` p43 | 0 | 4116 | second accepted page, same evidence |
| q24 Which register reads the current level of the GPIO pins? | table | `rp2040-datasheet` p48 | 0 | 1937 | p48: SIO GPIO_IN at offset 0x004, described as the input value for GPIO pins. |
| q25 How does a voltage divider split the supply voltage between resistors? | mechanism | `liec-dc` p182 | 0 | 2061 | pp. 182-183 work a three-resistor series example; each drop is a fixed proportion of the supply, set by the resistance ratio. |
| q25 (same question) | mechanism | `liec-dc` p183 | 0 | 2396 | second accepted page, same evidence |
| q26 What is the difference between a latch and a flip-flop? | compare | `liec-digital` p319 | 0 | 1510 | p319: a latch responds to its data inputs while enable is high; p320: a flip-flop responds only on the enable edge. |
| q26 (same question) | compare | `liec-digital` p320 | 0 | 1671 | second accepted page, same evidence |

## Refusals

| Question | Why it is not in the corpus |
| --- | --- |
| q14 Who won the 2022 FIFA World Cup? | Not in the corpus; tests that the model does not answer from outside knowledge. |
| q15 How do I configure an STM32 timer for PWM output? | Adjacent embedded topic, absent from the corpus: the RP2040 datasheet is not an STM32 reference. |
| q27 What is the maximum clock frequency of the STM32F103? | Adjacent embedded topic absent from the corpus: the RP2040 datasheet is not an STM32 reference. |
| q28 How does the self-attention mechanism in a transformer work? | Adjacent to the retrieval literature, but no paper on transformer attention is in the corpus. |
| q29 What are the physical dimensions of the ESP32-WROOM-32 module? | Adjacent hardware question; the corpus has RP2040 package data only, not ESP32 modules. |

## Three that needed a second look

- **q08 OSI layers.** p32 holds Figure 1.13 with the full stack, but only p33 names the
  layers in prose, and the physical layer is implied by the figure alone. Both pages are
  accepted; scoring it against p32 only would have marked a correct answer wrong.
- **q22 TCP states.** The state names run through p243 prose, while the diagram is
  Figure 5.7 on p244. Accepting one page but not the other would score the figure as a
  retrieval miss when the answer used the figure.
- **q16 race condition.** The phrase also appears in the relay chapter of `liec-digital`
  (p313, p316) for a circuit settling unpredictably at power-up. The expected page is the
  OS one; the ambiguity is documented as a known failure in `docs/progress.md` and is
  resolved structurally by `--doc`.

## A figure with zero images

`ostep-cpu-intro` p6 holds Figure 4.2, the process state-transition diagram, and the loader
reports `image_count = 0` for it. The figure is vector art: PyMuPDF finds 17 drawing paths and
no raster images on that page. So the image count is not a figure detector, and the page-image
stage must render pages rather than look for embedded bitmaps; `src/pageimage.py` does that now.
Two of the three figure questions are like this; only `cn-systems-approach` carries raster
figures.
