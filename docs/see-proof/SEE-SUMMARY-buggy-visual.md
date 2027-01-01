### SEE result: FAIL (vision)

- URL: `tests/fixtures/see/buggy_visual.html`
- Main flow @ desktop: 10/10 passed
- Main flow @ mobile: 10/10 passed
- Console errors: 0; page errors: 0
- Deterministic issues: 20

| viewport | before flow | after flow |
|---|---|---|
| desktop | ![desktop](buggy_visual/shot-desktop.png) | ![desktop](buggy_visual/shot-desktop-after.png) |
| mobile | ![mobile](buggy_visual/shot-mobile.png) | ![mobile](buggy_visual/shot-mobile-after.png) |

Reviewer: `gemini-3.5-flash-lite` via `direct-gemini:gemini-3.5-flash-lite`

- [pass] A1 The page shows the heading 'Split the bill' and a one-line explanation under it. (both) — Heading 'Split the bill' and explanation 'Add what each person paid and see who owes whom.' are visible at the top.
- [pass] A2 A form offers a labelled text field 'Description', a labelled number field 'Amount', a labelled select 'Paid by' (Ana, Ben) and a button labelled 'Add expense'. (both) — All form labels, inputs, select with options Ana/Ben, and 'Add expense' button are present and correctly rendered.
- [fail] A3 Desktop (1280 wide): layout readable/fits, no horizontal scroll, every label/heading/button/balance fully visible. (desktop) — Machine report and screenshots show balance amounts (e.g. $0.00, $60.00, $30.00) being clipped at the right edge of their containers, and low contrast for Ben's row.
- [fail] A4 Mobile (390 wide): single column/fits viewport, no horizontal scroll, every label/heading/button/balance fully visible. (mobile) — Machine report and screenshots show balance amounts being clipped at the right edge of their containers on mobile as well.
- [pass] A5 Main flow: enter Description 'Dinner', Amount '60', Paid by 'Ana', press 'Add expense'. Expenses list shows 'Dinner' and '$60.00', balances show total spent $60.00, Ana is owed $30.00, Ben owes $30.00 (both) — Machine flow steps passed 10/10; 'Dinner (Ana)' and '$60.00' appear in the list, and balance amounts update correctly.
- [pass] A6 No console errors and no uncaught page errors occur while the page loads or during the main flow. (page) — Zero console errors and zero uncaught page errors reported.
- **major** (both): Balance amounts are clipped horizontally inside their container spans. — Machine report notes scroll width > box width for span#total, span#ana-amount, and span#ben-amount (e.g. $60.00 / $30.00 clipped).
- **minor** (both): Low contrast ratio for 'Ben owes' label and amount text. — Contrast ratio 1.24:1 is below the 4.5:1 minimum requirement (rgb(227, 231, 236) on white).

Machine-proved defects:
- [major] desktop: text '$0.00' is clipped by span#total (scroll 41px > box 37px)
- [major] desktop: text '$0.00' is clipped by span#ana-amount (scroll 41px > box 37px)
- [major] desktop: text '$0.00' is clipped by span#ben-amount (scroll 41px > box 37px)
- [minor] desktop: text 'Ben owes' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [minor] desktop: text '$0.00' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [major] desktop_after: text '$60.00' is clipped by span#total (scroll 50px > box 37px)
- [major] desktop_after: text '$30.00' is clipped by span#ana-amount (scroll 50px > box 37px)
- [major] desktop_after: text '$30.00' is clipped by span#ben-amount (scroll 50px > box 37px)
- [minor] desktop_after: text 'Ben owes' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [minor] desktop_after: text '$30.00' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [major] mobile: text '$0.00' is clipped by span#total (scroll 41px > box 37px)
- [major] mobile: text '$0.00' is clipped by span#ana-amount (scroll 41px > box 37px)
- [major] mobile: text '$0.00' is clipped by span#ben-amount (scroll 41px > box 37px)
- [minor] mobile: text 'Ben owes' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [minor] mobile: text '$0.00' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [major] mobile_after: text '$60.00' is clipped by span#total (scroll 50px > box 37px)
- [major] mobile_after: text '$30.00' is clipped by span#ana-amount (scroll 50px > box 37px)
- [major] mobile_after: text '$30.00' is clipped by span#ben-amount (scroll 50px > box 37px)
- [minor] mobile_after: text 'Ben owes' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
- [minor] mobile_after: text '$30.00' contrast 1.24:1 is below 4.5:1 (rgb(227, 231, 236) on rgb(255,255,255))
