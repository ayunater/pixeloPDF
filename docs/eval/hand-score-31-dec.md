# Hand-scored answer quality (31 Dec 2026)

> **Historical record:** this run used the earlier 24-answer set on the eight-document corpus,
> which included the four OSTEP chapters removed in v1.0.2 along with their 11 questions and
> derived index files. The current corpus has four documents and `data/questions.jsonl` has 18
> questions: 13 answerable (q03, q07, q08, q11, q12, q19-q26) and 5 refusal (q14, q15, q27-q29).
> Three of the four partly answers (q05, q09, q16) belonged to OSTEP and are no longer in the
> sheet. The scores and answers below are kept as originally recorded and were not re-run.

The Phase 1 table checks whether the right page was cited; it does not say whether the prose was
right. This page scores the prose of a fixed 24-answer set: every answerable question in
`data/questions.jsonl` (q01-q13 and q16-q26). The five refusal questions are excluded because
they test abstention, not answer quality. The set was fixed before this run and was not edited
afterwards.

| Setting | Value |
| --- | --- |
| Answer model | `qwen3.5-4b` through LM Studio (`http://127.0.0.1:1234/v1`), thinking off |
| Embedding model | `text-embedding-nomic-embed-text-v1.5` |
| Retrieval | top 5 pages, hybrid (BM25 + cosine) |
| Answer call | the app's default `ask()` call: temperature 0.1, 8k context, pages up to 4,000 chars |
| Run | `python scripts/run_hand_score.py --out docs/eval/hand-score-31-dec.json` |
| Raw answers | `docs/eval/hand-score-31-dec.json` (question, evidence note, retrieved and cited pages, latency, full answer) |
| Time | 550.7 s for the 24 answers; mean 22.9 s per answer (min 13.5 s, max 39.8 s) |

**Scoring.** The author read each answer against the evidence note in `docs/eval/ground-truth.md`
and the cited pages, and marked it:

- **correct**: answers the question with no material error;
- **partly**: some of the answer is right, but a material part is wrong or missing;
- **wrong**: misses or contradicts the main point, or refuses an answerable question.

The scoring is not blind and not machine-checked: the same person wrote the questions, built
the system and assigned the scores, and the grader knows the expected answer. It is a
hand-scored baseline, not an independent benchmark.

## Result: 20 correct, 4 partly, 0 wrong (24 answers)

All 24 answers cited at least one expected page, so the Phase 1 citation column is still 24/24;
the prose itself is fully correct in 20 of 24.

| Tag | Answers | Correct | Partly | Wrong |
| --- | --- | --- | --- | --- |
| compare | 4 | 4 | 0 | 0 |
| definition | 7 | 6 | 1 | 0 |
| figure | 3 | 2 | 1 | 0 |
| mechanism | 4 | 3 | 1 | 0 |
| procedure | 3 | 2 | 1 | 0 |
| table | 3 | 3 | 0 | 0 |
| **overall** | **24** | **20** | **4** | **0** |

| Question | Tag | Score | Cited pages | Why |
| --- | --- | --- | --- | --- |
| q01: What is a process? | definition | Correct | ostep-cpu-intro/p10, ostep-cpu-intro/p9 | Defines a process as a running program and lists its state (address space, registers, open files), matching p1/p10. |
| q02: What is a thread? | definition | Correct | ostep-threads-intro/p5, ostep-threads-intro/p4, ostep-threads-intro/p1, ostep-threads-intro/p3 | Defines a thread as like a separate process but sharing the address space, with its own registers and program counter; the parallelism and blocking reasons are accurate. |
| q03: What is a protocol? | definition | Correct | cn-systems-approach/p27, cn-systems-approach/p29 | Matches p27: the abstract objects making up the layers, providing a communication service through service and peer interfaces; distinguishes specification from implementation. |
| q04: What is a page table? | definition | Correct | ostep-vm-paging/p6, ostep-vm-paging/p5, ostep-vm-paging/p3 | Defines the page table as the per-process structure mapping virtual page numbers to physical frame numbers, citing both p3 and p6. |
| q05: What does the operating system do to get a program running? | procedure | Partly | ostep-cpu-intro/p4, ostep-cpu-intro/p3 | Gives the loading step (eager or lazy) correctly, then stops; omits allocating and initialising the stack, heap and I/O (argc/argv, stdin/stdout/stderr) and jumping to main(), which is most of what p5 lists. |
| q06: Why does the operating system save registers when switching processes? | mechanism | Correct | ostep-cpu-intro/p8 | Saving register values to memory when a process stops and restoring them when it resumes, called a context switch; matches p8. |
| q07: Which registers set the output level of a GPIO pin? | table | Correct | rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51, rp2040-datasheet/p31 | Names both GPIO_OUT and GPIO_HI_OUT with their offsets, roles and read/write aliases; matches p30 and the p48/p51 detail. |
| q08: What are the seven layers of the OSI model? | figure | Correct | cn-systems-approach/p32, cn-systems-approach/p33 | Lists all seven OSI layers in order with a correct one-line role for each, citing p32 and p33. |
| q09: What transitions are possible between process states? | figure | Partly | cn-systems-approach/p245, cn-systems-approach/p243, ostep-cpu-intro/p6, ostep-cpu-intro/p10 | Names Running to Ready, Ready to Running and Blocked to Ready correctly, but replaces Running to Blocked with an impossible Ready to Blocked transition, so one edge of Figure 4.2 is wrong and one is missing; the TCP-state aside is irrelevant. |
| q10: What is the difference between fork and exec? | compare | Correct | ostep-cpu-api/p6, ostep-cpu-api/p11, ostep-cpu-api/p5, ostep-cpu-api/p14 | Contrasts fork (a copy; child returns 0, parent gets the PID) with exec (replaces the program image and never returns), and why the split enables redirection and pipes; matches p11 with p6/p5. |
| q11: How are components connected in a series circuit versus a parallel circuit? | compare | Correct | liec-dc/p142, liec-dc/p208, liec-dc/p141, liec-dc/p207 | Series is end-to-end on one path; parallel is across two sets of common points with multiple paths; matches p142. |
| q12: What is the difference between TCP and UDP? | compare | Correct | cn-systems-approach/p237, cn-systems-approach/p34, cn-systems-approach/p256, cn-systems-approach/p234 | Accurate across reliability, connection orientation, flow and congestion control, record boundaries and demultiplexing; the core distinction is UDP unreliable datagrams versus a TCP reliable byte stream on p34. |
| q13: How does paging translate a virtual address into a physical address? | mechanism | Correct | ostep-vm-paging/p8, ostep-vm-paging/p4, ostep-vm-paging/p5 | Walks the translation correctly: split VPN and offset, index the table from the base register, fetch the PFN from the PTE, shift and OR with the offset, then access memory; matches p4/p5/p8. |
| q16: What is a race condition? | definition | Partly | liec-digital/p313, ostep-threads-intro/p13, liec-digital/p316 | Leads with the relay/logic-circuit sense (mutually-exclusive events in different circuit elements) and spends most of the answer on it. The concurrent-programming sentence from p13 is accurate, but the two senses are blended again instead of giving the OS definition first; without that sentence it would be wrong. |
| q17: What is a linear page table? | definition | Correct | ostep-vm-paging/p6 | An array indexed by the VPN whose PTE gives the PFN, citing p6. |
| q18: What does the wait() system call do? | procedure | Correct | ostep-cpu-api/p4, ostep-cpu-api/p11 | A parent blocks until the child finishes and exits, then wait returns; mentions deterministic ordering; matches p4 and p11. |
| q19: How do the two NOR gates in an S-R latch store one bit? | mechanism | Partly | liec-digital/p312 | Gives the latch states and truth table correctly (S=1 sets, R=1 resets, both 0 holds, both 1 invalid/illegal), but never says the two NOR gates are cross-coupled, each output feeding the other input, which is the mechanism the question asks for; it only says the circuit latches. |
| q20: Which input combination is invalid for an S-R latch? | table | Correct | liec-digital/p312, liec-digital/p315, liec-digital/p316 | S=R=1 drives Q and not-Q both to 0 and is the invalid/illegal state; the added gated E=1 case is also correct. |
| q21: How does TCP establish a connection? | procedure | Correct | cn-systems-approach/p242 | Describes the three-way handshake and its three messages with initial sequence numbers and acknowledgements, matching p242/p243; the second message's SYN flag is not named (minor). |
| q22: What states does a TCP connection pass through while it is opened and closed? | figure | Correct | cn-systems-approach/p245, cn-systems-approach/p243, cn-systems-approach/p242 | Lists the opening states (CLOSED, LISTEN, SYN_SENT, SYN_RCVD, ESTABLISHED) and the closing sequences including TIME_WAIT; matches p243-p245 and cites p243. |
| q23: What is a hardware spinlock? | definition | Correct | rp2040-datasheet/p31, rp2040-datasheet/p45, rp2040-datasheet/p46 | 32 one-bit spinlocks, polling, a read claims and returns non-zero or zero, any write releases, core 0 wins a tie; matches p31 and the p43-p46 detail. |
| q24: Which register reads the current level of the GPIO pins? | table | Correct | rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51 | Names GPIO_IN for the user GPIOs and GPIO_HI_IN for the QSPI bank, and notes output read-back is not the pin input; matches p48. |
| q25: How does a voltage divider split the supply voltage between resistors? | mechanism | Correct | liec-dc/p183, liec-dc/p201 | Explains the fixed resistor ratio E_n = E_total x (R_n/R_total), independent of supply voltage; matches pp. 182-183. |
| q26: What is the difference between a latch and a flip-flop? | compare | Correct | liec-digital/p324, liec-digital/p322, liec-digital/p320, liec-digital/p323 | A latch responds whenever enable is high while a flip-flop adds a pulse detector and responds only on the clock edge (enable renamed clock); matches p319/p320. |

## What the scores say

- The four partly answers are two different failures. **q05** and **q19** cite the right page
  and are accurate as far as they go, but leave out a major part of the answer (the stack, heap
  and I/O setup in q05; the cross-coupled NOR feedback in q19). **q09** and **q16** are muddled
  by other retrieved pages: q09 calls a Ready to Blocked transition, which does not exist, and
  brings in unrelated TCP state names because the TCP pages ranked above the right OSTEP page;
  q16 leads with the relay-circuit sense of race condition from `liec-digital` and only then
  gives the concurrency sense in a later sentence.
- That is the same lesson as the Phase 1 note: a citation hit certifies that the right page was
  in the prompt, not that the prose is right. The default unscoped path still lets a same-phrase
  page from another document win the ranking for q16. The scope switch remains the workaround.
- The figure tag is 2/3 correct rather than the 0/3 Hit@1 of the Phase 1 table: q08's OSI list
  and q22's TCP state list are both complete enough in prose, while q09 is the one transition
  error. Retrieval rank and answer quality are measuring different things.
- There were no wrong or refused answers in this set, so the result says nothing about how
  often the model would refuse an answerable question or contradict a page outright. Five
  refusal questions are not scored here. One model, one run, one non-blind grader: q16 is the
  clearest score that another grader could reasonably call wrong.

## Full answers

Everything below is printed from `docs/eval/hand-score-31-dec.json` as the script wrote it; the
answer text is not edited. Each block gives the evidence note, the pages the model cited, the
five retrieved pages and the latency, followed by the answer.

### q01 (Correct) - What is a process?

- Tag: definition
- Evidence: p1 gives the definition (a running program); p10's key-terms aside restates it.
- Cited: ostep-cpu-intro/p10, ostep-cpu-intro/p9
- Retrieved: ostep-cpu-intro/p10, ostep-cpu-intro/p8, ostep-cpu-intro/p9, ostep-cpu-intro/p4, ostep-cpu-api/p11
- Refused: no
- Latency: 13.5 s
- Why: Defines a process as a running program and lists its state (address space, registers, open files), matching p1/p10.

> A process is the major OS abstraction of a running program [1]. It can be described by its state at any point in time, which includes the contents of memory in its address space, the contents of CPU registers (such as the program counter and stack pointer), and information about I/O like open files [1]. Conceptually, it is viewed simply as a running program [3].

### q02 (Correct) - What is a thread?

- Tag: definition
- Evidence: p1 defines a thread as like a process but sharing the address space.
- Cited: ostep-threads-intro/p5, ostep-threads-intro/p4, ostep-threads-intro/p1, ostep-threads-intro/p3
- Retrieved: ostep-threads-intro/p5, ostep-threads-intro/p4, ostep-threads-intro/p1, ostep-threads-intro/p3, ostep-threads-intro/p6
- Refused: no
- Latency: 26.7 s
- Why: Defines a thread as like a separate process but sharing the address space, with its own registers and program counter; the parallelism and blocking reasons are accurate.

> Based on the provided documents, a thread can be defined as follows:
> 
> A thread is an abstraction for a single running process that introduces more than one point of execution within a program (i.e., multiple Program Counters or PCs being fetched and executed) [3]. It is very much like a separate process, with its own private set of registers used for computation, but the key difference is that threads share the same address space and thus can access the same data [3]. The state of a single thread includes a program counter (PC), while context switching between threads involves saving and restoring register states using Thread Control Blocks (TCBs) without needing to switch page tables [3].
> 
> Threads are used primarily for two reasons:
> 1. **Parallelism:** To utilize multiple processors by assigning portions of work to different threads, allowing tasks like processing large arrays to be sped up on multiprocessor systems [4].
> 2. **Avoiding Blocking:** To prevent a program from getting stuck due to slow I/O operations (such as disk I/O or page faults). While one thread waits for I/O, the scheduler can switch to other threads that are ready to run, allowing overlap of I/O with computation within the same program [4].
> 
> When created, a new thread runs independently of the caller; its execution order is determined by the OS scheduler and may occur before or after the creation completes [1][2].

### q03 (Correct) - What is a protocol?

- Tag: definition
- Evidence: p27 defines protocols as the abstract objects making up the layers.
- Cited: cn-systems-approach/p27, cn-systems-approach/p29
- Retrieved: cn-systems-approach/p27, cn-systems-approach/p441, cn-systems-approach/p34, cn-systems-approach/p234, cn-systems-approach/p29
- Refused: no
- Latency: 23.4 s
- Why: Matches p27: the abstract objects making up the layers, providing a communication service through service and peer interfaces; distinguishes specification from implementation.

> A protocol provides a communication service that higher-level objects (such as application processes, or perhaps higher-level protocols) use to exchange messages [1]. A protocol defines two different interfaces: first, a service interface to other objects on the same computer that want to use its communication services; and second, a peer interface to its counterpart (peer) on another machine. The service interface defines the operations that local objects can perform on the protocol, while the peer interface defines the form and meaning of messages exchanged between protocol peers to implement the communication service [1].
> 
> In addition, a protocol refers to both the abstract interfaces (operations defined by the service interface and the form/meaning of messages) and the module that actually implements these two interfaces. The former is generally referred to as a protocol specification, while the latter is the implementation module [5].

### q04 (Correct) - What is a page table?

- Tag: definition
- Evidence: p3 defines it; p6's data-structure aside repeats the definition.
- Cited: ostep-vm-paging/p6, ostep-vm-paging/p5, ostep-vm-paging/p3
- Retrieved: ostep-vm-paging/p6, ostep-vm-paging/p5, ostep-vm-paging/p3, ostep-vm-paging/p14, ostep-vm-paging/p7
- Refused: no
- Latency: 19.1 s
- Why: Defines the page table as the per-process structure mapping virtual page numbers to physical frame numbers, citing both p3 and p6.

> A page table is one of the most important data structures in the memory management subsystem of a modern OS [1]. It stores virtual-to-physical address translations, allowing the system to know where each page of an address space actually resides in physical memory [1]. The major role of the page table is to store address translations for each of the virtual pages of the address space, thus letting us know where in physical memory each page resides [3]. It acts as a per-process data structure that maps virtual addresses (or virtual page numbers) to physical addresses (physical frame numbers) [2][3].

### q05 (Partly) - What does the operating system do to get a program running?

- Tag: procedure
- Evidence: p4 introduces loading and Figure 4.1; p5 lists stack, heap and I/O setup.
- Cited: ostep-cpu-intro/p4, ostep-cpu-intro/p3
- Retrieved: ostep-cpu-intro/p4, ostep-cpu-intro/p3, ostep-cpu-intro/p1, ostep-cpu-intro/p9, ostep-cpu-intro/p2
- Refused: no
- Latency: 14.2 s
- Why: Gives the loading step (eager or lazy) correctly, then stops; omits allocating and initialising the stack, heap and I/O (argc/argv, stdin/stdout/stderr) and jumping to main(), which is most of what p5 lists.

> To get a program running, the operating system must load its code and any static data (such as initialized variables) from disk into memory within the address space of the process [1]. This loading can be performed eagerly (all at once before execution) or lazily (loading pieces only as needed during execution), depending on the OS design [2].

### q06 (Correct) - Why does the operating system save registers when switching processes?

- Tag: mechanism
- Evidence: p8's xv6 aside: registers are saved when a process stops and restored when it restarts.
- Cited: ostep-cpu-intro/p8
- Retrieved: ostep-cpu-intro/p8, ostep-cpu-intro/p12, ostep-cpu-api/p9, ostep-threads-intro/p1, ostep-cpu-intro/p3
- Refused: no
- Latency: 16.9 s
- Why: Saving register values to memory when a process stops and restoring them when it resumes, called a context switch; matches p8.

> The operating system saves registers when switching processes to restore them later so that the process can be resumed running [1]. Specifically, when a process is stopped, its register values are saved to memory; by restoring these values back into the physical registers, the OS can resume execution of that process [1]. This technique is referred to as a context switch [1].

### q07 (Correct) - Which registers set the output level of a GPIO pin?

- Tag: table
- Evidence: p30: GPIO_OUT and GPIO_HI_OUT set the output level high or low.
- Cited: rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51, rp2040-datasheet/p31
- Retrieved: rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51, rp2040-datasheet/p31, rp2040-datasheet/p52
- Refused: no
- Latency: 20.8 s
- Why: Names both GPIO_OUT and GPIO_HI_OUT with their offsets, roles and read/write aliases; matches p30 and the p48/p51 detail.

> Based on the provided documents, the registers that set the output level of a GPIO pin are **GPIO_OUT** and **GPIO_HI_OUT**.
> 
> * The **GPIO_OUT** register (Offset 0x010) sets the output level for user GPIOs 0 to 29 [2].
> * The **GPIO_HI_OUT** register (Offset 0x030) sets the output level for the QSPI IO bank pins [3].
> 
> Both registers are Read/Write (RW), and reading back these registers returns the last value written, not the input state from the pins [2][3]. Additionally, atomic SET, CLR, and XOR aliases exist for these registers to allow safe concurrent access between cores [1][4].

### q08 (Correct) - What are the seven layers of the OSI model?

- Tag: figure
- Evidence: p33 names application, presentation, session, transport, network and data link; p32 is Figure 1.13 with the full stack, and the physical layer is only implied.
- Cited: cn-systems-approach/p32, cn-systems-approach/p33
- Retrieved: cn-systems-approach/p31, cn-systems-approach/p32, cn-systems-approach/p33, cn-systems-approach/p34, cn-systems-approach/p109
- Refused: no
- Latency: 24.0 s
- Why: Lists all seven OSI layers in order with a correct one-line role for each, citing p32 and p33.

> Based on the provided documents, here is the list of the seven layers of the OSI model, starting from the bottom and working up [2][3]:
> 
> 1. **Physical layer**: Handles the transmission of raw bits over a communications link.
> 2. **Data link layer**: Collects a stream of bits into a larger aggregate called a frame.
> 3. **Network layer**: Handles routing among nodes within a packet-switched network; the unit of data exchanged is typically called a packet.
> 4. **Transport layer**: Implements what has been called a process-to-process channel; the unit of data exchanged is commonly called a message.
> 5. **Session layer**: Provides a name space used to tie together potentially different transport streams that are part of a single application (e.g., managing audio and video streams in a teleconferencing application).
> 6. **Presentation layer**: Concerned with the format of data exchanged between peers (e.g., integer size, byte order, or video stream formatting).
> 7. **Application layer**: Includes protocols like HTTP that enable web browsers to request pages from servers and other popular applications [3].

### q09 (Partly) - What transitions are possible between process states?

- Tag: figure
- Evidence: p6 holds Figure 4.2 and the blocked-state definition, with the transition prose.
- Cited: cn-systems-approach/p245, cn-systems-approach/p243, ostep-cpu-intro/p6, ostep-cpu-intro/p10
- Retrieved: cn-systems-approach/p245, cn-systems-approach/p243, ostep-cpu-intro/p6, ostep-cpu-intro/p10, cn-systems-approach/p244
- Refused: no
- Latency: 23.9 s
- Why: Names Running to Ready, Ready to Running and Blocked to Ready correctly, but replaces Running to Blocked with an impossible Ready to Blocked transition, so one edge of Figure 4.2 is wrong and one is missing; the TCP-state aside is irrelevant.

> Based on the provided documents, here are the possible transitions between process states:
> 
> * **Running to Ready:** A process is moved from running to ready when it has been descheduled [3].
> * **Ready to Running:** A process is moved from ready to running when it has been scheduled by the OS [3][4].
> * **Blocked to Ready:** Once a process becomes blocked (e.g., by initiating an I/O operation), it moves to the ready state again once some event occurs, such as I/O completion [3].
> * **Ready to Blocked:** A process transitions to the blocked state when it performs an operation that makes it not ready to run until another event takes place, such as initiating an I/O request [3][4].
> 
> The documents do not explicitly describe transitions involving the TCP states (such as LISTEN or ESTABLISHED) in relation to general "process" states like Ready/Running/Blocked, although they mention that application processes invoke operations on TCP which can trigger state changes within the TCP protocol itself [1][2]. The question specifically asks about "process states," for which sources [3] and [4] provide a detailed mapping.

### q10 (Correct) - What is the difference between fork and exec?

- Tag: compare
- Evidence: p11's key API terms: fork creates a copy, exec replaces the program image.
- Cited: ostep-cpu-api/p6, ostep-cpu-api/p11, ostep-cpu-api/p5, ostep-cpu-api/p14
- Retrieved: ostep-cpu-api/p6, ostep-cpu-api/p11, ostep-cpu-api/p5, ostep-cpu-api/p4, ostep-cpu-api/p14
- Refused: no
- Latency: 26.3 s
- Why: Contrasts fork (a copy; child returns 0, parent gets the PID) with exec (replaces the program image and never returns), and why the split enables redirection and pipes; matches p11 with p6/p5.

> Based on the provided documents, here are the differences between `fork` and `exec`:
> 
> * **Purpose:** The `fork` system call creates a new process (a copy of the parent), whereas the `exec` family of system calls allows a child process to break free from its similarity to its parent and execute an entirely new program [2].
> * **Process Identity:** A successful call to `fork` returns 0 in the child process and the process ID of the newly created process in the parent, effectively creating two processes that are nearly identical copies [2][3]. In contrast, a successful call to `exec` never returns; instead, it transforms the currently running program into a different one by loading code from an executable file, overwriting its current code segment and static data, and re-initializing the heap, stack, and other parts of memory space [1].
> * **Functionality:** `fork` is useful when you want to run copies of the same program (or prepare for running a different one), while `exec` is specifically used when you want to run a program that is different from the calling program [3][5]. The separation of these two calls allows features like input/output redirection and pipes, as it lets code be executed between the fork and exec steps [1].

### q11 (Correct) - How are components connected in a series circuit versus a parallel circuit?

- Tag: compare
- Evidence: p142: series end-to-end (one path), parallel across two sets of common points.
- Cited: liec-dc/p142, liec-dc/p208, liec-dc/p141, liec-dc/p207
- Retrieved: liec-dc/p142, liec-dc/p208, liec-dc/p139, liec-dc/p141, liec-dc/p207
- Refused: no
- Latency: 14.7 s
- Why: Series is end-to-end on one path; parallel is across two sets of common points with multiple paths; matches p142.

> In a **series** circuit, all components are connected end-to-end to form only one path for electrons to flow [1][5]. In contrast, in a **parallel** circuit, all components are connected across each other's leads (forming exactly two sets of electrically common points), creating multiple paths for electrons to flow from one end of the battery to the other [2][4].

### q12 (Correct) - What is the difference between TCP and UDP?

- Tag: compare
- Evidence: p34: TCP is a reliable byte stream, UDP an unreliable datagram channel.
- Cited: cn-systems-approach/p237, cn-systems-approach/p34, cn-systems-approach/p256, cn-systems-approach/p234
- Retrieved: cn-systems-approach/p237, cn-systems-approach/p34, cn-systems-approach/p256, cn-systems-approach/p234, cn-systems-approach/p267
- Refused: no
- Latency: 32.2 s
- Why: Accurate across reliability, connection orientation, flow and congestion control, record boundaries and demultiplexing; the core distinction is UDP unreliable datagrams versus a TCP reliable byte stream on p34.

> Based on the provided documents, here are the differences between TCP and UDP:
> 
> * **Reliability:** TCP guarantees reliable, in-order delivery of a byte stream [1][4]. In contrast, UDP provides an unreliable datagram delivery channel (or message-oriented service) where messages sent may not be received exactly as sent [2][3].
> * **Connection Orientation:** TCP is a connection-oriented protocol that supports a pair of byte streams flowing in each direction (full-duplex), whereas UDP is described as a simple demultiplexing protocol without this complexity [1][4].
> * **Flow Control:** TCP includes a flow-control mechanism for its byte streams to allow the receiver to limit how much data the sender can transmit at a given time, preventing the sender from over-running the receiver's capacity [1]. UDP does not have this feature; it is limited only by the best-effort service of the underlying network [4].
> * **Congestion Control:** TCP implements a highly tuned congestion-control mechanism to prevent sending too much data and overloading the network, while UDP does not [1][3].
> * **Record Boundaries:** TCP is a byte-stream protocol that does not interject record boundaries between bytes; it relies on application logic or specific features (like sequence numbers) if records are needed [3]. UDP supports distinct messages where the message sent is exactly the same length as the message received, allowing for clear record boundaries [3].
> * **Demultiplexing:** Both protocols support demultiplexing mechanisms that allow multiple application programs on a host to communicate simultaneously using ports [1][4]. However, TCP's header contains fields related to its connection state (like sequence numbers), while UDP uses source and destination port numbers for identification [3].

### q13 (Correct) - How does paging translate a virtual address into a physical address?

- Tag: mechanism
- Evidence: p4 splits the address into VPN and offset and works the example; p5 finishes it.
- Cited: ostep-vm-paging/p8, ostep-vm-paging/p4, ostep-vm-paging/p5
- Retrieved: ostep-vm-paging/p3, ostep-vm-paging/p2, ostep-vm-paging/p8, ostep-vm-paging/p4, ostep-vm-paging/p5
- Refused: no
- Latency: 28.8 s
- Why: Walks the translation correctly: split VPN and offset, index the table from the base register, fetch the PFN from the PTE, shift and OR with the offset, then access memory; matches p4/p5/p8.

> To translate a virtual address into a physical address using paging, the system performs the following steps [3][4]:
> 
> 1. **Split the Virtual Address**: The hardware splits the virtual address into two components: the **Virtual Page Number (VPN)** and the **offset** within the page [3].
>  * The VPN is extracted by masking the virtual address with a `VPN_MASK` and shifting it right by the number of offset bits (`SHIFT`). This can be calculated as: `VPN = (VirtualAddress & VPN_MASK) >> SHIFT` [3].
>  * The offset is extracted using an `OFFSET_MASK`: `offset = VirtualAddress & OFFSET_MASK` [3].
> 
> 2. **Calculate Page Table Entry Address**: Using the VPN, the hardware calculates the address of the specific entry in the process's page table. It uses a base register that holds the physical address of the start of the page table:
>  * `PTEAddr = PageTableBaseRegister + (VPN * sizeof(PTE))` [3].
> 
> 3. **Fetch and Translate**: The hardware fetches the **Page Table Entry (PTE)** from memory at the calculated address. The PTE contains the **Physical Frame Number (PFN)**.
>  * To form the final physical address, the PFN is shifted left by `SHIFT` bits to align with the offset, and then bitwise OR'd with the original offset: `PhysAddr = (PFN << SHIFT) | offset` [3].
> 
> 4. **Access Memory**: Finally, the hardware uses the resulting physical address (`PhysAddr`) to fetch data from physical memory [3][5].

### q16 (Partly) - What is a race condition?

- Tag: definition
- Evidence: p10 defines it after the shared-counter example; p13 lists it among the key concurrency terms.
- Cited: liec-digital/p313, ostep-threads-intro/p13, liec-digital/p316
- Retrieved: liec-digital/p314, liec-digital/p313, ostep-threads-intro/p13, liec-digital/p316, ostep-threads-intro/p14
- Refused: no
- Latency: 20.1 s
- Why: Leads with the relay/logic-circuit sense (mutually-exclusive events in different circuit elements) and spends most of the answer on it. The concurrent-programming sentence from p13 is accurate, but the two senses are blended again instead of giving the OS definition first; without that sentence it would be wrong.

> A race condition occurs when two mutually-exclusive events are simultaneously initiated through different circuit elements by a single cause [2]. In the context of relay circuits, this happens when both relays start in their de-energized states and "race" to become latched on as they receive power through the normally-closed contact of the other relay [2]. Similarly, in concurrent programming, a race condition arises if multiple threads of execution enter a critical section at roughly the same time; both attempt to update the shared data structure, leading to a surprising (and perhaps undesirable) outcome [3].
> 
> In sequential systems, specifically logic circuits, it is defined as a state where two mutually-exclusive events are simultaneously initiated by a single cause [4].

### q17 (Correct) - What is a linear page table?

- Tag: definition
- Evidence: p6: an array indexed by the VPN, whose PTE gives the physical frame number.
- Cited: ostep-vm-paging/p6
- Retrieved: ostep-vm-paging/p14, ostep-vm-paging/p6, ostep-vm-paging/p5, ostep-vm-paging/p3, ostep-vm-paging/p11
- Refused: no
- Latency: 18.3 s
- Why: An array indexed by the VPN whose PTE gives the PFN, citing p6.

> A linear page table is the simplest form of a data structure used to map virtual addresses (or virtual page numbers) to physical addresses (physical frame numbers). It functions as an array where the operating system indexes by the virtual page number (VPN) to look up the corresponding page-table entry (PTE), which contains the desired physical frame number (PFN) [2].

### q18 (Correct) - What does the wait() system call do?

- Tag: procedure
- Evidence: p4 opens section 5.2 on wait(), used by a parent to wait for a child to finish.
- Cited: ostep-cpu-api/p4, ostep-cpu-api/p11
- Retrieved: ostep-cpu-api/p4, ostep-cpu-api/p14, ostep-cpu-api/p11, ostep-cpu-api/p1, ostep-cpu-api/p15
- Refused: no
- Latency: 19.9 s
- Why: A parent blocks until the child finishes and exits, then wait returns; mentions deterministic ordering; matches p4 and p11.

> The `wait` system call allows a parent process to wait for its child process to complete execution [3]. When called by the parent, it blocks (delays the parent's execution) until the child finishes running and exits; upon completion, the parent becomes unblocked and `wait` returns in the parent [1]. This mechanism ensures deterministic output ordering when combined with specific code examples, as the parent will not proceed to print its message until the child has finished [1].

### q19 (Partly) - How do the two NOR gates in an S-R latch store one bit?

- Tag: mechanism
- Evidence: p312: each output feeds back to the other input; S=1,R=0 sets Q=1, R=1,S=0 resets, S=R=0 holds the previous state.
- Cited: liec-digital/p312
- Retrieved: liec-digital/p312, liec-digital/p318, liec-digital/p322, liec-digital/p323, liec-digital/p316
- Refused: no
- Latency: 28.9 s
- Why: Gives the latch states and truth table correctly (S=1 sets, R=1 resets, both 0 holds, both 1 invalid/illegal), but never says the two NOR gates are cross-coupled, each output feeding the other input, which is the mechanism the question asks for; it only says the circuit latches.

> The two NOR gates in an S-R latch store one bit by maintaining two stable states (set and reset) where the outputs are opposite to each other. When both inputs (S and R) are 0, the circuit "latches" its prior state [1]. Specifically:
> - If set (S=1, R=0), the output Q becomes 1 and not-Q becomes 0 [1].
> - If reset (R=1, S=0), the output Q becomes 0 and not-Q becomes 1 [1].
> 
> This latching behavior allows the circuit to retain a single bit of information even after the inputs return to 0. The document notes that making both S and R equal to 1 is an invalid or illegal state because it forces both outputs to 0, violating the requirement that Q and not-Q be in opposite states [1].

### q20 (Correct) - Which input combination is invalid for an S-R latch?

- Tag: table
- Evidence: p312's truth table: S=R=1 drives both Q and not-Q to 0, called the invalid or illegal state.
- Cited: liec-digital/p312, liec-digital/p315, liec-digital/p316
- Retrieved: liec-digital/p323, liec-digital/p317, liec-digital/p312, liec-digital/p315, liec-digital/p316
- Refused: no
- Latency: 23.9 s
- Why: S=R=1 drives Q and not-Q both to 0 and is the invalid/illegal state; the added gated E=1 case is also correct.

> Based on the provided documents, the invalid (or illegal) input combination for an S-R latch occurs when both **S** and **R** are equal to 1 [3][4]. In this state, both outputs Q and not-Q become 0, which violates the requirement that they be opposite states [3].
> 
> Additionally, in a gated S-R latch (which includes an Enable input E), the combination where **E=1**, **S=1**, and **R=1** results in an invalid output state of 0 for both Q and not-Q [5].

### q21 (Correct) - How does TCP establish a connection?

- Tag: procedure
- Evidence: p242 names the three-way handshake and Figure 5.6; p243 walks SYN, SYN-ACK with Ack=y+1, then ACK.
- Cited: cn-systems-approach/p242
- Retrieved: cn-systems-approach/p242, cn-systems-approach/p238, cn-systems-approach/p245, cn-systems-approach/p431, cn-systems-approach/p241
- Refused: no
- Latency: 23.8 s
- Why: Describes the three-way handshake and its three messages with initial sequence numbers and acknowledgements, matching p242/p243; the second message's SYN flag is not named (minor).

> TCP establishes a connection using an algorithm called a three-way handshake, which involves the exchange of three messages between the client and server [1]. The process begins when the client (the active participant) sends a segment to the server stating its initial sequence number with the SYN flag set (Flags = SYN, SequenceNum = x) [1]. The server then responds with a single segment that acknowledges the client's sequence number (Flags = ACK, Ack = x + 1) and states its own initial sequence number [1]. Finally, the client sends another segment acknowledging the server's sequence number to complete the connection establishment [1]. This exchange allows both parties to agree on parameters such as starting sequence numbers for their respective byte streams [1].

### q22 (Correct) - What states does a TCP connection pass through while it is opened and closed?

- Tag: figure
- Evidence: p244 holds Figure 5.7, the state-transition diagram; p243 introduces the states for opening and closing.
- Cited: cn-systems-approach/p245, cn-systems-approach/p243, cn-systems-approach/p242
- Retrieved: cn-systems-approach/p245, cn-systems-approach/p243, cn-systems-approach/p431, cn-systems-approach/p242, cn-systems-approach/p310
- Refused: no
- Latency: 39.8 s
- Why: Lists the opening states (CLOSED, LISTEN, SYN_SENT, SYN_RCVD, ESTABLISHED) and the closing sequences including TIME_WAIT; matches p243-p245 and cites p243.

> Based on the provided documents, here are the states a TCP connection passes through during opening and closing:
> 
> **Connection Opening (Establishment):**
> * **CLOSED**: The initial state for all connections [2].
> * **LISTEN**: Entered when the server invokes a passive open operation [1][2][4].
> * **SYN_RCVD**: Transitioned to when a SYN segment arrives from the client [2].
> * **SYN_SENT**: Transitioned to by the client after sending a SYN segment (active open) [2][4].
> * **ESTABLISHED**: Reached when the three-way handshake is complete and data transfer begins [1][2].
> 
> **Connection Closing (Termination):**
> The specific path depends on which side closes first or if they close simultaneously. There are three primary combinations described:
> 
> 1. **This side closes first:**
>  * ESTABLISHED → FIN_WAIT_1 → FIN_WAIT_2 → TIME_WAIT → CLOSED [1].
> 2. **The other side closes first:**
>  * ESTABLISHED → CLOSE_WAIT → LAST_ACK → CLOSED [1].
> 3. **Both sides close at the same time:**
>  * ESTABLISHED → FIN_WAIT_1 → CLOSING → TIME_WAIT → CLOSED [1].
> 
> Additionally, there is a rare fourth sequence involving a transition from FIN_WAIT_1 directly to TIME_WAIT (without passing through CLOSING or LAST_ACK), though the specific states following this are not fully detailed in the text beyond leading to TIME_WAIT and eventually CLOSED [1]. The document notes that once in the **TIME_WAIT** state, the connection cannot move to **CLOSED** until it has waited for two times the maximum IP datagram lifetime (2 * 120 seconds) [1].

### q23 (Correct) - What is a hardware spinlock?

- Tag: definition
- Evidence: p31: 32 one-bit spinlocks for mutually-exclusive access; p43: a read claims the lock, any write releases it.
- Cited: rp2040-datasheet/p31, rp2040-datasheet/p45, rp2040-datasheet/p46
- Retrieved: rp2040-datasheet/p31, rp2040-datasheet/p45, rp2040-datasheet/p29, rp2040-datasheet/p46, rp2040-datasheet/p44
- Refused: no
- Latency: 24.1 s
- Why: 32 one-bit spinlocks, polling, a read claims and returns non-zero or zero, any write releases, core 0 wins a tie; matches p31 and the p43-p46 detail.

> A hardware spinlock is a one-bit flag mapped to different addresses (from SPINLOCK0 to SPINLOCK31) that can be used by software to manage mutually-exclusive access to shared resources [2][4]. The SIO provides 32 such hardware spinlocks, which allow cores to attempt to claim locks via polling ("spinning") until successfully acquired [1]. When a core reads from a spinlock address, it returns zero if the lock is already locked or a nonzero value (specifically `0x1 << lock number`) and simultaneously claims the lock if available; writing any value releases the lock [2][4]. If two cores attempt to claim the same lock on the same clock cycle, core 0 succeeds while core 1 fails [1][2].

### q24 (Correct) - Which register reads the current level of the GPIO pins?

- Tag: table
- Evidence: p48: SIO GPIO_IN at offset 0x004, described as the input value for GPIO pins.
- Cited: rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51
- Retrieved: rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p31, rp2040-datasheet/p51, rp2040-datasheet/p29
- Refused: no
- Latency: 20.3 s
- Why: Names GPIO_IN for the user GPIOs and GPIO_HI_IN for the QSPI bank, and notes output read-back is not the pin input; matches p48.

> The register that reads the current level (input value) of the GPIO pins is **GPIO_IN** [1][2].
> 
> According to the datasheet, reading this register allows the processor to sample the current state of the GPIOs. Specifically:
> * For Bank 0 (user GPIOs), it returns all 30 values in a single read [1].
> * For the QSPI IO bank, the corresponding register is **GPIO_HI_IN**, which reads input values for pins SCLK through SD3 [2][4].
> 
> The datasheet notes that reading back an output register (like GPIO_OUT) gives the last value written, not the actual input from the pins [2].

### q25 (Correct) - How does a voltage divider split the supply voltage between resistors?

- Tag: mechanism
- Evidence: pp. 182-183 work a three-resistor series example; each drop is a fixed proportion of the supply, set by the resistance ratio.
- Cited: liec-dc/p183, liec-dc/p201
- Retrieved: liec-dc/p183, liec-dc/p201, liec-dc/p194, liec-dc/p254, liec-dc/p181
- Refused: no
- Latency: 18.0 s
- Why: Explains the fixed resistor ratio E_n = E_total x (R_n/R_total), independent of supply voltage; matches pp. 182-183.

> A voltage divider splits the total supply voltage into fractional portions of constant ratio based on the resistance values in a series circuit [1]. The voltage drop across any individual resistor ($E_n$) is determined by multiplying the total voltage ($E_{total}$) by the ratio of that resistor's resistance ($R_n$) to the total resistance ($R_{total}$), expressed as $E_n = E_{total} \times (R_n / R_{total})$ [1]. This means the proportion or division of the voltage is fixed regardless of changes in the supply voltage, provided the circuit remains a series configuration [1][2].

### q26 (Correct) - What is the difference between a latch and a flip-flop?

- Tag: compare
- Evidence: p319: a latch responds to its data inputs while enable is high; p320: a flip-flop responds only on the enable edge.
- Cited: liec-digital/p324, liec-digital/p322, liec-digital/p320, liec-digital/p323
- Retrieved: liec-digital/p324, liec-digital/p308, liec-digital/p322, liec-digital/p320, liec-digital/p323
- Refused: no
- Latency: 28.8 s
- Why: A latch responds whenever enable is high while a flip-flop adds a pulse detector and responds only on the clock edge (enable renamed clock); matches p319/p320.

> Based on the provided documents, here is the difference between a latch and a flip-flop:
> 
> * **Enable Mechanism:** A flip-flop is defined as a latch circuit with a "pulse detector" circuit connected to its enable (E) input [1]. This pulse detector ensures the device is enabled only for a brief moment on either the rising or falling edge of a clock pulse, whereas a standard latch remains enabled while the signal is high [3][4].
> * **Triggering:** Latches respond to inputs whenever the enable signal is high (for however long it remains high) [4], while flip-flops are "edge-triggered," meaning they only respond during the brief transition of the clock signal from low to high (positive edge) or high to low (negative edge) [1][3].
> * **Signal Renaming:** In a flip-flop, the enable signal is renamed to be the "clock" signal [4].
> * **State Maintenance:** The invalid state for an S-R flip-flop is maintained only during the short period when the pulse detector allows the latch to be enabled; after this time, the outputs latch into either the set or reset state [5]. Conversely, without an enable signal (as in a standard latch), an invalid output state cannot be maintained [5].
