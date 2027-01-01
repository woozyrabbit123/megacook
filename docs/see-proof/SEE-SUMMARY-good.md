### SEE result: PASS (vision)

- URL: `tests/fixtures/see/good.html`
- Main flow @ desktop: 10/10 passed
- Main flow @ mobile: 10/10 passed
- Console errors: 0; page errors: 0
- Deterministic issues: 0

| viewport | before flow | after flow |
|---|---|---|
| desktop | ![desktop](good/shot-desktop.png) | ![desktop](good/shot-desktop-after.png) |
| mobile | ![mobile](good/shot-mobile.png) | ![mobile](good/shot-mobile-after.png) |

Reviewer: `gemini-3.5-flash-lite` via `direct-gemini:gemini-3.5-flash-lite`

- [pass] A1 The page shows the heading 'Split the bill' and a one-line explanation under it. (both) — Heading 'Split the bill' and sub-text 'Add what each person paid and see who owes whom.' are clearly visible on both desktop and mobile screenshots.
- [pass] A2 A form offers a labelled text field 'Description', a labelled number field 'Amount', a labelled select 'Paid by' (Ana, Ben) and a button labelled 'Add expense'. (both) — Form controls with labels 'Description', 'Amount', 'Paid by', and button 'Add expense' are present and verified in both screenshots and machine evidence.
- [pass] A3 Desktop (1280 wide): the layout is readable and fits the viewport — no horizontal scrollbar, and every label, heading, button and balance is fully visible. (desktop) — Machine report confirms horizontal_overflow: False (scrollWidth 1280 vs viewport 1280), and desktop screenshots show all elements clearly.
- [pass] A4 Mobile (390 wide): the layout is a single column and fits the viewport — no horizontal scrollbar, and every label, heading, button and balance is fully visible. (mobile) — Machine report confirms horizontal_overflow: False (scrollWidth 390 vs viewport 390), single column layout, and mobile screenshots show all elements clearly.
- [pass] A5 Main flow: enter Description 'Dinner', Amount '60', Paid by 'Ana', press 'Add expense'. The Expenses list then shows 'Dinner' and '$60.00', and balances show 'Total spent' '$60.00', 'Ana is owed' '$30 (both) — Desktop/mobile after screenshots and machine flow steps confirm Expenses shows 'Dinner (Ana)' and '$60.00', and balances update correctly to 'Total spent' '$60.00', 'Ana is owed' '$30.00', 'Ben owes' '$30.00'.
- [pass] A6 No console errors and no uncaught page errors occur while the page loads or during the main flow. (page) — Machine evidence reports 0 console errors and 0 uncaught page errors.
