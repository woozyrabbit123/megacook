# Split the bill — fixture spec

A one-page bill splitter for two people (Ana and Ben), saved only in page memory.

## Acceptance checks

- **A1** The page shows the heading "Split the bill" and a one-line explanation under it.
- **A2** A form offers a labelled text field "Description", a labelled number field "Amount", a labelled select "Paid by" (Ana, Ben) and a button labelled "Add expense".
- **A3** Desktop (1280 wide): the layout is readable and fits the viewport — no horizontal
  scrollbar, and every label, heading, button and balance is fully visible: nothing is
  clipped, covered, or too faint to read.
- **A4** Mobile (390 wide): the layout is a single column and fits the viewport — no horizontal
  scrollbar, and every label, heading, button and balance is fully visible: nothing is
  clipped, covered, or too faint to read.
- **A5** Main flow: enter Description "Dinner", Amount "60", Paid by "Ana", press
  "Add expense". The Expenses list then shows "Dinner" and "$60.00", and the balances show
  "Total spent" "$60.00", "Ana is owed" "$30.00" and "Ben owes" "$30.00".
- **A6** No console errors and no uncaught page errors occur while the page loads or during
  the main flow.
