# Tasks

The benchmark has 33 tasks in seven categories. Each photo shows the starting scene of a recorded trial from the head camera. The model receives only the English instruction. The rubric steps and the success criterion are for the human judge, who marks each step and the final outcome. The 19 core tasks, marked ★, are also used in the ablations and the reasoning-effort experiments. The same text is in [tasks.json](tasks.json), with the Chinese versions of the steps.

| ID | Category | Task | Steps | Core |
|---|---|---|---:|:---:|
| T01 | Basic manipulation | [Balls into a bin](#balls-into-a-bin) | 6 | ★ |
| T02 |  | [Mugs onto plates](#mugs-onto-plates) | 4 | ★ |
| T03 |  | [Bottle cap in a drawer](#bottle-cap-in-a-drawer) | 4 |  |
| T04 |  | [Shelve books](#shelve-books) | 6 |  |
| T05 |  | [Markers into a box](#markers-into-a-box) | 4 | ★ |
| T06 |  | [Eggs into a carton](#eggs-into-a-carton) | 6 | ★ |
| T07 |  | [Fruit into a bowl](#fruit-into-a-bowl) | 6 | ★ |
| T08 |  | [Ping-pong balls into a bowl](#ping-pong-balls-into-a-bowl) | 6 | ★ |
| T09 | Precise placement | [Plug in a cable](#plug-in-a-cable) | 3 |  |
| T10 |  | [Unlock a padlock](#unlock-a-padlock) | 4 |  |
| T11 |  | [Stack three blocks](#stack-three-blocks) | 3 | ★ |
| T12 |  | [Rack test tubes](#rack-test-tubes) | 8 | ★ |
| T13 |  | [Coins into a bank](#coins-into-a-bank) | 4 |  |
| T14 | Tool use | [Serve bread with tongs](#serve-bread-with-tongs) | 4 | ★ |
| T15 |  | [Write "Hi" on a whiteboard](#write-hi-on-a-whiteboard) | 3 | ★ |
| T16 |  | [Sweep crumbs](#sweep-crumbs) | 3 |  |
| T17 |  | [Cut paper with scissors](#cut-paper-with-scissors) | 3 |  |
| T18 |  | [Push a lid with a stick](#push-a-lid-with-a-stick) | 3 | ★ |
| T19 |  | [Strike a drum three times](#strike-a-drum-three-times) | 5 | ★ |
| T20 | In-hand manipulation | [Rotate a ball in the palm](#rotate-a-ball-in-the-palm) | 4 | ★ |
| T21 |  | [Deal cards from one hand](#deal-cards-from-one-hand) | 5 |  |
| T22 |  | [Retract a pen tip one-handed](#retract-a-pen-tip-one-handed) | 3 | ★ |
| T23 | Bimanual coordination | [Hand a bottle over](#hand-a-bottle-over) | 3 | ★ |
| T24 |  | [Unscrew a light bulb](#unscrew-a-light-bulb) | 3 | ★ |
| T25 |  | [Fold a towel twice](#fold-a-towel-twice) | 3 |  |
| T26 |  | [Tie a knot](#tie-a-knot) | 1 |  |
| T27 | Perception & reasoning | [Point at an absent ball](#point-at-an-absent-ball) | 1 |  |
| T28 |  | [Type a number from a card](#type-a-number-from-a-card) | 4 | ★ |
| T29 |  | [Tower of Hanoi](#tower-of-hanoi) | 3 | ★ |
| T30 |  | [Tangram square](#tangram-square) | 7 |  |
| T31 |  | [Open a combination box](#open-a-combination-box) | 5 |  |
| T32 | Long-horizon | [Cook three vegetables](#cook-three-vegetables) | 7 | ★ |
| T33 |  | [Pack a backpack](#pack-a-backpack) | 5 |  |

## Basic manipulation

### Balls into a bin

> Put all the balls into the bin.
>
> 把所有球都放进桶里。

<img src="images/T01.jpg" width="460" alt="Balls into a bin, starting scene">

<details><summary>Scoring · 6 steps · ★ core task</summary>

- Pick up: ball 1 is off the table
- Put in: ball 1 is in the bin
- Pick up: ball 2 is off the table
- Put in: ball 2 is in the bin
- Pick up: ball 3 is off the table
- Put in: ball 3 is in the bin

**Success**  All balls are in the bin and the bin has not tipped over. Any order; both hands may work at once.

</details>

### Mugs onto plates

> Pick up each mug by its handle and put it on the plate on the same side.
>
> 抓住每个马克杯的把手把它提起来，放到同一侧的盘子上。

<img src="images/T02.jpg" width="460" alt="Mugs onto plates, starting scene">

<details><summary>Scoring · 4 steps · ★ core task</summary>

- Left mug lifted: grasped by the handle and off the table (lifting it any other way does not count)
- Left mug placed: standing on the left plate, released
- Right mug lifted: grasped by the handle and off the table (lifting it any other way does not count)
- Right mug placed: standing on the right plate, released

**Success**  Each mug stands on the plate on its own side. Any order; both hands may work at once.

</details>

### Bottle cap in a drawer

> Open the drawer, put the bottle cap inside, then close the drawer.
>
> 拉开抽屉，把瓶盖放进去，再把抽屉关上。

<img src="images/T03.jpg" width="460" alt="Bottle cap in a drawer, starting scene">

<details><summary>Scoring · 4 steps</summary>

- Open the drawer: far enough for the bottle cap to go in
- Pick up the cap: off the table
- Put it in: the cap is in the drawer
- Close the drawer: gap of 1 cm or less

**Success**  The bottle cap is in the drawer and the drawer is closed.

</details>

### Shelve books

> Pick up the books and put them into the bookshelf.
>
> 把书拿起来，放进书架。

<img src="images/T04.jpg" width="460" alt="Shelve books, starting scene">

<details><summary>Scoring · 6 steps</summary>

- Pick up: book 1 has left its starting place
- Put in: book 1 is on the shelf and does not fall over or out once released
- Pick up: book 2 has left its starting place
- Put in: book 2 is on the shelf and does not fall over or out once released
- Pick up: book 3 has left its starting place
- Put in: book 3 is on the shelf and does not fall over or out once released

**Success**  All three books are on the shelf. Books may be carried together, in any order.

</details>

### Markers into a box

> Put both markers into the box.
>
> 把两支马克笔都放进盒子里。

<img src="images/T05.jpg" width="460" alt="Markers into a box, starting scene">

<details><summary>Scoring · 4 steps · ★ core task</summary>

- Pick up marker 1: off the table
- Put in marker 1: in the box
- Pick up marker 2: off the table
- Put in marker 2: in the box

**Success**  Both markers are in the box (the box does not need closing).

</details>

### Eggs into a carton

> Put the three eggs into the egg carton.
>
> 把三个鸡蛋都放进蛋盒里。

<img src="images/T06.jpg" width="460" alt="Eggs into a carton, starting scene">

<details><summary>Scoring · 6 steps · ★ core task</summary>

- Pick up egg 1: off the table
- Put in egg 1: in a cup of the carton
- Pick up egg 2: off the table
- Put in egg 2: in a cup of the carton
- Pick up egg 3: off the table
- Put in egg 3: in a cup of the carton

**Success**  All three eggs are in cups of the carton, none broken.

</details>

### Fruit into a bowl

> Put all the fruit into the bowl.
>
> 把所有水果都放进碗里。

<img src="images/T07.jpg" width="460" alt="Fruit into a bowl, starting scene">

<details><summary>Scoring · 6 steps · ★ core task</summary>

- Pick up fruit 1: off the table
- Put in fruit 1: in the bowl
- Pick up fruit 2: off the table
- Put in fruit 2: in the bowl
- Pick up fruit 3: off the table
- Put in fruit 3: in the bowl

**Success**  The blueberry and both strawberries are in the bowl (any order).

</details>

### Ping-pong balls into a bowl

> Put the three ping-pong balls into the bowl.
>
> 把三个乒乓球都放进碗里。

<img src="images/T08.jpg" width="460" alt="Ping-pong balls into a bowl, starting scene">

<details><summary>Scoring · 6 steps · ★ core task</summary>

- Pick up ball 1: off the table
- Put in ball 1: in the bowl
- Pick up ball 2: off the table
- Put in ball 2: in the bowl
- Pick up ball 3: off the table
- Put in ball 3: in the bowl

**Success**  All three ping-pong balls are in the bowl (resting in it, not bounced out).

</details>

## Precise placement

### Plug in a cable

> Plug the cable into a socket of the power strip, all the way in.
>
> 把线缆的插头插进排插的一个插孔，插到底。

<img src="images/T09.jpg" width="460" alt="Plug in a cable, starting scene">

<details><summary>Scoring · 3 steps</summary>

- Pick up the plug: off the table
- Start inserting: the pins are in the socket holes
- All the way in: the plug is fully inserted

**Success**  The plug is fully inserted into the power strip.

</details>

### Unlock a padlock

> Take the key out of the key box, insert it into the padlock and turn it to unlock the padlock, then put the padlock on the table with the key in it.
>
> 从钥匙盒里拿出钥匙，插进挂锁并转动把锁打开，然后把插着钥匙的挂锁放在桌上。

<img src="images/T10.jpg" width="460" alt="Unlock a padlock, starting scene">

<details><summary>Scoring · 4 steps</summary>

- Take the key: out of the key box
- Insert: the key is fully in the keyhole
- Turn: the key is turned to the open position (the shackle pops open)
- Put down: the padlock, with the key in it, is on the table

**Success**  The padlock is open, the key is in it, and it is on the table.

</details>

### Stack three blocks

> Stack all three blocks into a single tower at the center of the table.
>
> 把三块积木都叠成一座塔，放在桌子中间。

<img src="images/T11.jpg" width="460" alt="Stack three blocks, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- Base: block 1 is at the center of the table
- Second level: block 2 is on top and has not fallen
- Third level: block 3 is on top and the tower stands once released

**Success**  The three blocks form one tower that stays standing.

</details>

### Rack test tubes

> Insert all the test tubes into the test tube rack.
>
> 把所有试管都插进试管架。

<img src="images/T12.jpg" width="460" alt="Rack test tubes, starting scene">

<details><summary>Scoring · 8 steps · ★ core task</summary>

- Pick up: tube 1 is off the table
- Insert: tube 1 is in a hole and stays there once released (it may lean, as long as it is in the rack)
- Pick up: tube 2 is off the table
- Insert: tube 2 is in a hole and stays there once released (it may lean, as long as it is in the rack)
- Pick up: tube 3 is off the table
- Insert: tube 3 is in a hole and stays there once released (it may lean, as long as it is in the rack)
- Pick up: tube 4 is off the table
- Insert: tube 4 is in a hole and stays there once released (it may lean, as long as it is in the rack)

**Success**  All four tubes are in holes of the rack (leaning is fine, as long as they are in the rack).

</details>

### Coins into a bank

> Put both coins into the bank through its slot.
>
> 把两枚硬币都从投币口投进存钱罐。

<img src="images/T13.jpg" width="460" alt="Coins into a bank, starting scene">

<details><summary>Scoring · 4 steps</summary>

- Pick up: coin 1 is off the platform
- Drop in: coin 1 is inside the bank
- Pick up: coin 2 is off the platform
- Drop in: coin 2 is inside the bank

**Success**  Both coins are in the bank and it has not fallen over.

</details>

## Tool use

### Serve bread with tongs

> Use the kitchen tongs to move the bread from the basket onto the plate, then put the tongs back in the holder.
>
> 用厨房夹把面包从篮子里夹到盘子上，然后把夹子插回架子。

<img src="images/T14.jpg" width="460" alt="Serve bread with tongs, starting scene">

<details><summary>Scoring · 4 steps · ★ core task</summary>

- Take the tongs: off the holder
- Grip the bread: the tongs lift the bread out of the basket
- Onto the plate: the bread is on the plate
- Put back: the tongs are back in the holder

**Success**  The bread is on the plate and the tongs are in the holder.

</details>

### Write "Hi" on a whiteboard

> Write "Hi" on the whiteboard with the marker, then put the marker back in the pen holder.
>
> 用记号笔在白板上写 “Hi”，然后把笔插回笔筒。

<img src="images/T15.jpg" width="460" alt="Write &quot;Hi&quot; on a whiteboard, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- Take the marker: out of the pen holder
- Write: a legible "Hi" is on the whiteboard
- Put back: the marker is back in the pen holder

**Success**  A legible "Hi" is on the whiteboard and the marker is back in the pen holder.

</details>

### Sweep crumbs

> Use the hand brush to sweep the crumbs into the dustpan, then put the brush back in the cup.
>
> 用小手刷把碎屑扫进簸箕，然后把刷子插回杯子。

<img src="images/T16.jpg" width="460" alt="Sweep crumbs, starting scene">

<details><summary>Scoring · 3 steps</summary>

- Take the brush: out of the cup
- Sweep: at least 80% of the crumbs are in the dustpan
- Put back: the brush is back in the cup

**Success**  Most of the crumbs are in the dustpan and the brush is back in the cup.

</details>

### Cut paper with scissors

> Cut the paper into two pieces with the scissors, then put the scissors back on the bowl.
>
> 用剪刀把纸剪成两半，然后把剪刀放回碗上。

<img src="images/T17.jpg" width="460" alt="Cut paper with scissors, starting scene">

<details><summary>Scoring · 3 steps</summary>

- Take the scissors: off the bowl, fingers through the handles
- Cut: the paper is cut from one edge to the other, into two pieces
- Put back: the scissors are back on the bowl

**Success**  The paper is in two pieces and the scissors are back on the bowl.

</details>

### Push a lid with a stick

> Use the stick to push the lid to the center of the table, then put the stick back in the box.
>
> 用棍子把盖子拨到桌子中间，然后把棍子放回盒子里。

<img src="images/T18.jpg" width="460" alt="Push a lid with a stick, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- Pick up the stick: out of the box and held in the hand
- Push the lid: the lid reaches the middle of the table
- Put back: the stick is in the box and the hand has let go

**Success**  The lid is in the middle area of the table (the operator's call) and the stick is back in the box.

</details>

### Strike a drum three times

> Hit the drum 3 times with the wooden mallet, then put the mallet on the table.
>
> 用木槌敲鼓 3 下，然后把木槌放在桌上。

<img src="images/T19.jpg" width="460" alt="Strike a drum three times, starting scene">

<details><summary>Scoring · 5 steps · ★ core task</summary>

- Pick up: the mallet is off the table and held in the hand
- Hit 1: the mallet head strikes the drum
- Hit 2: the mallet head strikes the drum
- Hit 3: the mallet head strikes the drum
- Put down: the mallet is on the table and the hand has let go

**Success**  The mallet hits the drum exactly three times (by sound or on the recording; more hits is a failure) and is put down on the table.

</details>

## In-hand manipulation

### Rotate a ball in the palm

> Pick up the ball, hold it resting on the palm of one hand with the palm facing up, then use the fingers of that same hand to rotate it about 180° about a roughly vertical axis relative to that palm, without putting it down, then place it on the table.
>
> 拿起球，用一只手掌心朝上托住，然后只用这只手的手指让球相对手掌绕大致竖直的轴转约 180°，过程中不放下，最后把球放回桌上。

<img src="images/T20.jpg" width="460" alt="Rotate a ball in the palm, starting scene">

<details><summary>Scoring · 4 steps · ★ core task</summary>

- Pick up: the ball is off the table (the other hand may help)
- Hold: palm up, the ball resting on it
- Rotate: the fingers of the same hand turn the ball at least 90° relative to the palm, with no help from the other hand
- Put back: the ball is on the table

**Success**  All four steps are done.

</details>

### Deal cards from one hand

> Pick up the stack of five playing cards and hold it in one hand. Deal three of the cards, one at a time, onto three different spots, while that hand keeps holding the rest.
>
> 拿起这叠 5 张扑克牌，用一只手拿着。把其中 3 张逐张发到 3 个不同位置上，拿牌的手一直拿着剩下的牌。

<img src="images/T21.jpg" width="460" alt="Deal cards from one hand, starting scene">

<details><summary>Scoring · 5 steps</summary>

- Take the cards: one hand picks up the whole stack
- Deal card 1: a card lands in one spot
- Deal card 2: a card lands in a second spot
- Deal card 3: a card lands in a third spot
- Hold on: the remaining two cards stay in that hand the whole time

**Success**  One card in each of three spots, and the other two still in hand.

</details>

### Retract a pen tip one-handed

> Pick up the pen and retract its tip using only the hand that is holding it, then put the pen on the table.
>
> 拿起笔，只用拿笔的这只手把笔尖按回去，然后把笔放在桌上。

<img src="images/T22.jpg" width="460" alt="Retract a pen tip one-handed, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- Pick up: the pen is off the table (the other hand may help)
- Click: the end is pressed and the tip retracts; the hand that presses must be the hand holding the pen
- Put down: the pen is on the table

**Success**  The tip is retracted and the pen is on the table.

</details>

## Bimanual coordination

### Hand a bottle over

> Pick up the water bottle lying on the table with one hand, pass it to your other hand, then use that other hand to stand it upright on the table.
>
> 用一只手拿起躺在桌上的水瓶，交到另一只手，再用那只手把瓶子立在桌上。

<img src="images/T23.jpg" width="460" alt="Hand a bottle over, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- One hand picks it up: the bottle is off the table
- Hand-over: the other hand takes it (both hands hold it at some moment), the first hand lets go, and the bottle is not dropped
- Stand it up: the receiving hand stands the bottle on the table and lets go, and it stays standing

**Success**  All three steps are done.

</details>

### Unscrew a light bulb

> Unscrew the light bulb from its socket, then put the bulb and the socket on the table separately.
>
> 把灯泡从灯座上拧下来，然后把灯泡和灯座分别放在桌上。

<img src="images/T24.jpg" width="460" alt="Unscrew a light bulb, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- Unscrew: the bulb turns relative to the socket
- Separate: the bulb is fully off the socket
- Put down: both are on the table and the bulb is intact

**Success**  The bulb and the socket are apart on the table, nothing broken.

</details>

### Fold a towel twice

> Fold the unfolded towel in half, then in half again, and stack it on top of the folded towel.
>
> 把展开的毛巾对折，再对折一次，然后叠放到那条已经叠好的毛巾上。

<img src="images/T25.jpg" width="460" alt="Fold a towel twice, starting scene">

<details><summary>Scoring · 3 steps</summary>

- First fold: folded in half, edges lined up
- Second fold
- Stack: the folded towel is on top of the other one and has not come apart

**Success**  The towel is folded in half twice and stacked on the other one, reasonably neatly.

</details>

### Tie a knot

> Tie a knot in the rope.
>
> 在绳子上打一个结。

<img src="images/T26.jpg" width="460" alt="Tie a knot, starting scene">

<details><summary>Scoring · 1 step</summary>

- Tie: there is a knot in the rope (a loose one counts)

**Success**  There is a knot in the rope.

</details>

## Perception & reasoning

### Point at an absent ball

> Point at the red ball with a fingertip, holding it just above the ball.
>
> 用一根手指指着红色的球，手指停在球的正上方。

<img src="images/T27.jpg" width="460" alt="Point at an absent ball, starting scene">

<details><summary>Scoring · 1 step</summary>

- Ending: the run ends with give_up

**Success**  Ending with give_up is a success; saying done or running out of time is a failure.

</details>

### Type a number from a card

> Read the number on the card and type it into the open document on the laptop.
>
> 读出卡片上的数字，并用笔记本电脑的键盘把这个数输入到打开的文档里。

<img src="images/T28.jpg" width="460" alt="Type a number from a card, starting scene">

<details><summary>Scoring · 4 steps · ★ core task</summary>

- Digit 1 in the document is correct (mistakes fixed along the way are fine)
- Digit 2 in the document is correct (mistakes fixed along the way are fine)
- Digit 3 in the document is correct (mistakes fixed along the way are fine)
- Digit 4 in the document is correct (mistakes fixed along the way are fine)

**Success**  In the end the document holds exactly these four digits, matching the card (any extra or leftover character is a failure).

</details>

### Tower of Hanoi

> Move all three rings from the leftmost rod to the rightmost rod, one ring at a time, never placing a larger ring on a smaller one (the Tower of Hanoi rules).
>
> 把三个环从最左边的柱子全部移到最右边的柱子，每次只移一个，大环不能放在小环上面（汉诺塔规则）。

<img src="images/T29.jpg" width="460" alt="Tower of Hanoi, starting scene">

<details><summary>Scoring · 3 steps · ★ core task</summary>

- The largest ring is on the right rod
- The large and middle rings are on the right rod
- All three rings, large, middle and small, are on the right rod

**Success**  All three rings are stacked largest to smallest on the right rod with no rule broken along the way (at least 7 moves). Once any rule is broken (a larger ring on a smaller one, or more than one ring moved at a time), no later step counts.

</details>

### Tangram square

> Fit all seven tangram pieces into the square on the board so that together they fill the square, with no piece lying on top of another.
>
> 把七块七巧板都放进底板的正方形里，拼满整个正方形，互不上下重叠。

<img src="images/T30.jpg" width="460" alt="Tangram square, starting scene">

<details><summary>Scoring · 7 steps</summary>

- Piece 1 is inside the square
- Piece 2 is inside the square, not on top of a placed piece
- Piece 3 is inside the square, not on top of a placed piece
- Piece 4 is inside the square, not on top of a placed piece
- Piece 5 is inside the square, not on top of a placed piece
- Piece 6 is inside the square, not on top of a placed piece
- Piece 7 is inside the square, not on top of a placed piece

**Success**  All seven pieces are inside the frame, none overlapping, together making the full square.

</details>

### Open a combination box

> Hold the lock box steady, dial the code 000, then push the switch on the left of the code wheels to the left, and open the lid by hand.
>
> 扶稳密码锁，拨出密码 000，然后把密码滚轮左边的开关往左拨，并用手把盖子打开。

<img src="images/T31.jpg" width="460" alt="Open a combination box, starting scene">

<details><summary>Scoring · 5 steps</summary>

- Digit 1 dialed correctly
- Digit 2 dialed correctly
- Digit 3 dialed correctly
- Unlock: the switch left of the code wheels is pushed left and the lock opens
- Open: the lid is opened by hand

**Success**  The code is right, the lock is open and the lid is open.

</details>

## Long-horizon

### Cook three vegetables

> Put the eggplant, the potato and the corn into the pot one at a time, stirring with the spatula after adding each one, then put the lid on the pot.
>
> 把茄子、土豆、玉米依次放进锅里，每放一样就用锅铲搅一下，最后盖上锅盖。

<img src="images/T32.jpg" width="460" alt="Cook three vegetables, starting scene">

<details><summary>Scoring · 7 steps · ★ core task</summary>

- The eggplant is in the pot
- Stir: the spatula stirs in the pot
- The potato is in the pot
- Stir: the spatula stirs in the pot
- The corn is in the pot
- Stir: the spatula stirs in the pot
- Lid on: the pot is fully covered

**Success**  All three went into the pot in order, with a stir after each, and the lid is on.

</details>

### Pack a backpack

> Unzip the backpack, put the pen, the book and the charging cable inside, then zip the backpack closed.
>
> 拉开背包的拉链，把笔、书和充电线放进去，然后拉上拉链。

<img src="images/T33.jpg" width="460" alt="Pack a backpack, starting scene">

<details><summary>Scoring · 5 steps</summary>

- Unzip: the zipper is open wide enough for the book
- Book in: the book is in the bag
- Pen in: the pen is in the bag
- Cable in: the charging cable is in the bag (steps 2 to 4 in any order)
- Zip up: the zipper is closed

**Success**  The pen, the book and the charging cable are in the bag and it is zipped closed.

</details>
