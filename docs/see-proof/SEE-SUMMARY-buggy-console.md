### SEE result: FAIL (vision)

- URL: `tests/fixtures/see/buggy_console.html`
- Main flow @ desktop: 6/10 passed
- Main flow @ mobile: 6/10 passed
- Console errors: 2; page errors: 2
- Deterministic issues: 12

| viewport | before flow | after flow |
|---|---|---|
| desktop | ![desktop](buggy_console/shot-desktop.png) | ![desktop](buggy_console/shot-desktop-after.png) |
| mobile | ![mobile](buggy_console/shot-mobile.png) | ![mobile](buggy_console/shot-mobile-after.png) |

Reviewer: `gemini-3.5-flash-lite` via `direct-gemini:gemini-3.5-flash-lite`

- [pass] A1 The page shows the heading 'Split the bill' and a one-line explanation under it. (both) — Heading 'Split the bill' and explanation 'Add what each person paid and see who owes whom.' are visible.
- [pass] A2 A form offers a labelled text field 'Description', a labelled number field 'Amount', a labelled select 'Paid by' (Ana, Ben) and a button labelled 'Add expense'. (both) — All specified form fields and button are present and correctly labelled.
- [pass] A3 Desktop (1280 wide): the layout is readable and fits the viewport — no horizontal scrollbar, and every label, heading, button and balance is fully visible. (desktop) — No horizontal overflow, fully readable, layout fits desktop viewport.
- [pass] A4 Mobile (390 wide): the layout is a single column and fits the viewport — no horizontal scrollbar, and every label, heading, button and balance is fully visible. (mobile) — Single column layout, fits mobile viewport without horizontal overflow.
- [fail] A5 Main flow: enter Description 'Dinner', Amount '60', Paid by 'Ana', press 'Add expense'. The Expenses list shows 'Dinner' and '$60.00', balances show totals. (both) — Machine report shows steps 6-9 failed because 'Dinner', '$60.00', and updated balances were not found on the page after clicking 'Add expense'.
- [fail] A6 No console errors and no uncaught page errors occur while the page loads or during the main flow. (both) — Console error 'addExpense: cannot read balance of undefined' and uncaught page errors 'Cannot read properties of null (reading 'breakRender')' occurred.
- **blocker** (page): Uncaught page error 'Cannot read properties of null (reading 'breakRender')' and console error during add expense flow. — Machine evidence reports page errors and console errors preventing expense addition.
- **blocker** (both): Main flow fails to add and display expenses or update balances. — Machine evidence steps 6-9 failed (text not found for 'Dinner', '$60.00', and updated balances).

Machine-proved defects:
- [blocker] desktop: step 6 (expect_text) failed: AssertionError: text not found on page: 'Dinner'
- [blocker] desktop: step 7 (expect_text) failed: AssertionError: text not found on page: '$60.00'
- [blocker] desktop: step 8 (expect_text) failed: AssertionError: text not found on page: 'Ana is owed $30.00'
- [blocker] desktop: step 9 (expect_text) failed: AssertionError: text not found on page: 'Ben owes $30.00'
- [blocker] mobile: step 6 (expect_text) failed: AssertionError: text not found on page: 'Dinner'
- [blocker] mobile: step 7 (expect_text) failed: AssertionError: text not found on page: '$60.00'
- [blocker] mobile: step 8 (expect_text) failed: AssertionError: text not found on page: 'Ana is owed $30.00'
- [blocker] mobile: step 9 (expect_text) failed: AssertionError: text not found on page: 'Ben owes $30.00'
- [blocker] desktop: Cannot read properties of null (reading 'breakRender')
- [blocker] mobile: Cannot read properties of null (reading 'breakRender')
- [blocker] desktop: addExpense: cannot read balance of undefined
- [blocker] mobile: addExpense: cannot read balance of undefined
