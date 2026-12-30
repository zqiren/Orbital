<!--format DECISIONS holds durable decisions: the bullet line says what was chosen and why, in one sentence.-->
# DECISIONS

## Ordering
- Orders close at 18:00 the day before pickup, because the dough is made at 19:00.
  <!--mem id:de1b01 created:2026-10-05 touched:2026-11-02-->
  Rejected: closing at midnight, which left the night baker without a list.
  - Large orders (over 40 pieces) close two days before.
- User rule: never charge a card before the bakery has confirmed the order by phone.
  <!--mem id:de1b02 created:2026-10-06 touched:2026-10-06 evidence:"never charge anyone before we have called them"-->
- One order holds one pickup time, because split pickups were mixed up twice.
  <!--mem id:de1b03 created:2026-10-08 touched:2026-10-08-->
- 取消订单只接受电话，不接受邮件，因为邮件常常第二天才有人看。
  <!--mem id:de1b04 created:2026-10-09 touched:2026-10-09-->
  例外：节假日前一周也接受短信。

## Site
- The site is plain HTML with one small script, because the owner edits the menu in a text editor.
  <!--mem id:de1b05 created:2026-10-11 touched:2026-10-11-->
- Photos are stored at 1600 pixels wide; the page makes the small ones.
- Prices are shown with tax, as the shelf labels do.
  <!--mem id:de1b07 created:2026-10-12 touched:2026-10-12-->
- The allergen table is one page of its own, linked from every product.
- The address `orders@harbor-lane.example` receives every order as plain text.
  <!--mem id:de1b09 created:2026-10-15 touched:2026-10-15-->
  ```
  subject: Order 1042
  pickup: Saturday 09:30
  ```

## Words
- The site says "pickup", never "collection", because customers asked what collection meant.
  <!--mem id:de1b10 created:2026-10-18 touched:2026-10-18-->
- 中文页面用“自取”，不用“提货”。
  <!--mem id:de1b11 created:2026-10-19 touched:2026-10-19-->
