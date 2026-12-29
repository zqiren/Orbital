<!--format LESSONS holds durable heuristics and playbooks: the bullet line is the rule itself, in one sentence.-->
# LESSONS

## Before publishing
- Send one test order after every change to the form; a renamed field once dropped all phone numbers for a day.
  <!--mem id:le1c01 created:2026-10-20 touched:2026-10-20-->
  1. Order one roll for tomorrow.
  2. Check that the mail shows the phone number.
- Check the menu on a phone first: most orders come from phones.
  <!--mem id:le1c02 created:2026-10-21 touched:2026-10-21-->
- Clear the page cache after a price change, or yesterday's price stays for an hour.
- Publish before 14:00, so that somebody is still in the shop when something breaks.
  <!--mem id:le1c04 created:2026-10-24 touched:2026-10-24-->

## Files
- Photo names must not contain spaces; the upload cuts the name at the first one.
  <!--mem id:le1c05 created:2026-10-26 touched:2026-10-26-->
- The price list is exported with semicolons, so split on `;` and not on `,`.
  <!--mem id:le1c06 created:2026-10-27 touched:2026-10-27-->
  Seen in `data/prices.csv`, where "1,20" is one price.
- 导出的价目表是 GBK 编码，先转成 UTF-8 再读，否则“酥”字会变成乱码。
  <!--mem id:le1c07 created:2026-10-28 touched:2026-10-28-->
- Keep the old menu file until the new one has been online for a week.

## Pickup
- When two orders have the same name, ask for the last three digits of the phone number.
  <!--mem id:le1c09 created:2026-11-01 touched:2026-11-01-->
- Print the list at 05:30; the printer needs ten minutes to warm up in winter.
  <!--mem id:le1c10 created:2026-11-03 touched:2026-11-03-->
