// WS-13.F12: what a clinician does on the page of the alerts, in Chromium.
//
//   node alert_page_browser.js <scenario> <site> <stage>
//
// <site> is the origin that serves the page, <stage> the one with the /stage routes of alert_page_stage.py: they are two when
// the edge stands in between. Everything is found by its role and its label, as a screen reader finds it.
"use strict";

const assert = require("assert").strict;
const {chromium} = require("playwright");

const [wanted, site, stage] = process.argv.slice(2);
const ALERTS = "/api/v1/notifications/crisis-alerts";
const PAGE = `${ALERTS}/sign-in`;
const [PASSWORD, CODE, RECOVERY_CODE] = ["Synthetic-Pass-1", "123456", "abcde-fghjk"];
const PHONE = {width: 360, height: 640};
const scenarios = new Map();
const scenario = (name, run, options = {}) => scenarios.set(name, {run, options});

async function tell(path, body = {}) {
  const answer = await fetch(`${stage}/stage/${path}`, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  assert.equal(answer.status, 200, path);
  return answer.json();
}
const look = async (path) => (await fetch(`${stage}/stage/${path}`)).json();
const asked = async (end) => (await look("asked")).filter((one) => one.path.endsWith(end));
const ref = (alert) => alert.id.slice(0, 8);

class Clinician {
  constructor(page) {
    this.page = page;
  }
  open(fragment = "") {
    return this.page.goto(`${site}${PAGE}${fragment && `#${fragment}`}`);
  }
  button(name) {
    return this.page.getByRole("button", {name, exact: true});
  }
  async sees(text) {
    await this.page.getByText(text).first().waitFor({timeout: 8000});
  }
  async doesNotSee(text) {
    assert.equal(await this.page.getByText(text).filter({visible: true}).count(), 0, `${text} is on the page`);
  }
  async givePassword(person = "clinician", password = PASSWORD) {
    await this.page.getByLabel("Email").fill(`${person}@test.invalid`);
    await this.page.getByLabel("Password").fill(password);
    await this.button("Sign in").click();
  }
  async giveCode(code = CODE) {
    await this.page.getByLabel("Code").fill(code);
    await this.button("Continue").click();
  }
  async signIn(person) {
    await this.givePassword(person);
    await this.giveCode();
    await this.button("Sign out").waitFor();
  }
  card(alert) {
    return this.page.getByRole("article", {name: `Alert ${ref(alert)}`});
  }
}

// --- The way that the mail describes ---------------------------------------------------------------------------------------

scenario("from the mail to the record", async (me) => {
  const alert = await tell("open", {level: "CRITICAL", categories: ["suicidal_ideation"]});
  const other = await tell("open");
  await me.open(alert.id);
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(alert)}`}).waitFor();
  await me.signIn();
  const card = me.card(alert);
  await card.getByText("CRITICAL", {exact: true}).waitFor();
  await card.getByText("suicidal ideation").waitFor();
  await me.doesNotSee(alert.patient);
  const strong = (of, name) => of.getByRole("button", {name}).evaluate((one) => getComputedStyle(one).backgroundColor);
  assert.notEqual(await strong(card, "Acknowledge at level CRITICAL"), await strong(me.card(other), "Acknowledge at level HIGH"));
  await shot(me.page, "alert");
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await card.getByText("You have taken this alert over").waitFor();
  await card.getByText(alert.patient).waitFor();
  await shot(me.page, "acknowledged");
  assert.deepEqual(await look(`alert/${alert.id}`), {status: "acknowledged", by: "clinician@test.invalid", level: "CRITICAL"});
  assert.equal((await look(`alert/${other.id}`)).status, "open");
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  assert.equal((await look(`alert/${alert.id}`)).status, "acknowledged");
  await shot(me.page, "resolve");
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is resolved").waitFor();
  assert.equal((await look(`alert/${alert.id}`)).status, "resolved");
  assert.deepEqual((await asked("/acknowledge")).map((one) => one.body), [{level: "CRITICAL"}]);
  assert.deepEqual((await asked("/resolve")).map((one) => one.body), [{level: "CRITICAL"}]);
});

scenario("nothing is left behind", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  const address = me.page.url();
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(alert).getByText(alert.patient).waitFor();
  assert.equal(me.page.url(), address);
  const kept = await me.page.evaluate(async () => ({
    local: localStorage.length, session: sessionStorage.length, cookie: document.cookie, databases: (await indexedDB.databases()).length,
    names: window.name, entries: history.length, fields: [...document.querySelectorAll("input")].map((one) => one.value).join("")}));
  assert.deepEqual({...kept, entries: 0}, {local: 0, session: 0, cookie: "", databases: 0, names: "", entries: 0, fields: ""});
  const all = await look("asked");
  assert.ok(all.length >= 4);
  for (const one of all) {
    assert.ok(!one.sent_cookies && one.referer === null, one.path);
    assert.ok(one.query === "" || /^status=(open|acknowledged)$/.test(one.query), one.query);
    assert.ok(!one.path.endsWith("/refresh"));
  }
  await me.page.close({runBeforeUnload: true});
  await until(async () => (await asked("/auth/logout")).length === 1, "closing the page did not sign out");
});

scenario("a reload signs out", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  await me.page.reload();
  await me.button("Sign in").waitFor();
  assert.equal(await me.button("Sign out").count(), 0);
  await until(async () => (await asked("/auth/logout")).length === 1, "the reload did not sign out");
});

scenario("after the link of the mail", async (me) => {
  const alert = await tell("open");
  const {path} = await tell("link", {id: alert.id});
  await me.page.goto(site + path);
  await me.button("Acknowledge the alert").click();
  await me.page.getByRole("link", {name: "Sign in and acknowledge in your name"}).click();
  await me.signIn();
  const card = me.card(alert);
  await card.getByText("Somebody has acknowledged").waitFor();
  await card.getByRole("button", {name: "Take over in my name"}).click();
  await card.getByText(alert.patient).waitFor();
  assert.equal((await look(`alert/${alert.id}`)).by, "clinician@test.invalid");
});

// --- What changes meanwhile ------------------------------------------------------------------------------------------------

scenario("the level rose", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("rise", {id: alert.id});
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await card.getByText("The alert is not acknowledged").waitFor();
  await shot(me.page, "level-changed");
  assert.equal((await look(`alert/${alert.id}`)).status, "open");
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await card.getByText(alert.patient).waitFor();
  await tell("rise", {id: alert.id});
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is not resolved").waitFor();
  await quiet(me);  // the page still had to look, and what the clinician was told stays
  await card.getByText("The alert is not resolved. Nobody has acknowledged its latest crisis").waitFor({timeout: 500});
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await card.getByText("You have taken this alert over").waitFor();
});

scenario("a newer crisis", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await card.getByText(alert.patient).waitFor();
  await tell("again", {id: alert.id});
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("There was another crisis").waitFor();
  await shot(me.page, "newer-crisis");
  await card.getByRole("button", {name: "Yes, resolve"}).click();  // without the confirmation
  await card.getByText("Tick the box first").waitFor();
  assert.equal((await asked("/resolve")).length, 1);
  // Yet another one while the clinician looks: what they confirmed does not cover it.
  const {at} = await tell("again", {id: alert.id});
  await card.getByRole("checkbox", {name: "I have looked at the patient after this crisis"}).check();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await until(async () => (await asked("/resolve")).length === 2, "it was not sent");
  await card.getByRole("checkbox", {checked: false}).waitFor();  // the text is on the page since the first answer
  await card.getByText("There was another crisis").waitFor();
  await card.getByRole("checkbox").check();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is resolved").waitFor();
  const sent = (await asked("/resolve")).map((one) => one.body);
  assert.deepEqual(sent[0], {level: "HIGH"});
  assert.equal(sent[2].crisis_at, at);  // letter by letter as it came
  assert.notEqual(sent[1].crisis_at, at);
});

scenario("the alert about oneself", async (me) => {
  const alert = await tell("open", {about: "clinician@test.invalid", level: "CRITICAL"});
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByText("not in the list").waitFor();
  await shot(me.page, "not-in-the-list");
  await card.getByRole("button", {name: "Acknowledge", exact: true}).click();  // without the level of the mail
  await card.getByText("Choose the level first").waitFor();
  assert.equal((await asked("/acknowledge")).length, 0);
  await card.getByRole("radio", {name: "CRITICAL"}).check();
  await card.getByRole("button", {name: "Acknowledge", exact: true}).click();
  await card.getByText("This alert is about you, so another clinician has to take it over.").waitFor();
  await card.getByText("Phone the backup now").waitFor();
  await shot(me.page, "own-alert");
  assert.equal((await look(`alert/${alert.id}`)).status, "open");
  assert.equal(await card.getByRole("button").count(), 0);
});

scenario("another clinician was first", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await card.getByText("not in your name").waitFor();
  await me.doesNotSee(alert.patient);
  assert.equal((await look(`alert/${alert.id}`)).by, "second@test.invalid");
});

scenario("an alert that is resolved or does not exist", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn("admin");
  const card = me.card(alert);
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await card.getByText("not in your name").waitFor();  // an admin gets no record
  await tell("resolve", {id: alert.id, by: "second@test.invalid"});
  await card.getByRole("button", {name: "Take over in my name"}).click();
  await card.getByText("already resolved").waitFor();
  assert.equal(await card.getByRole("button").count(), 0);
  const unknown = {id: "00000000-0000-4000-8000-000000000009"};
  await me.page.getByText("Another alert, by its id").click();
  await me.page.getByLabel("Alert id").fill("bce3ebbf");
  await me.button("Show").click();
  await me.sees("This is no alert id");
  await me.page.getByLabel("Alert id").fill(` ${unknown.id} `);
  await me.button("Show").click();
  await me.card(unknown).getByRole("radio", {name: "HIGH"}).check();
  await me.card(unknown).getByRole("button", {name: "Acknowledge", exact: true}).click();
  await me.card(unknown).getByText("no alert with this id").waitFor();
});

scenario("another mail in the same tab", async (me) => {
  const [first, second] = [await tell("open"), await tell("open", {level: "CRITICAL"})];
  await me.open(first.id);
  await me.signIn();
  await me.card(first).waitFor();
  await me.open(second.id.toUpperCase());
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  await me.card(second).getByRole("button", {name: "Acknowledge at level CRITICAL"}).waitFor();
});

// --- What the page showed before is not what is true now -------------------------------------------------------------------

const DONE = "You have taken this alert over";
const NOBODY = /Nobody has acknowledged/;
const quiet = (me) => me.page.locator("body:not([data-busy])").waitFor();

async function takeOver(me, alert, name = "Acknowledge at level HIGH") {
  await me.card(alert).getByRole("button", {name}).click();
  await me.card(alert).getByText(DONE).waitFor();
}

scenario("back to an alert that rose meanwhile", async (me) => {
  const [first, second] = [await tell("open"), await tell("open")];
  const again = me.card(first).getByRole("button", {name: "Acknowledge at level CRITICAL"});
  await me.open(first.id);
  await me.signIn();
  await takeOver(me, first);
  await me.open(second.id);
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  await me.card(second).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  const ways = [
    () => me.open(first.id),
    () => me.open(first.id),  // the very same address once more, as from the next mail
    async () => {
      await me.page.getByText("Another alert, by its id").click();
      await me.page.getByLabel("Alert id").fill(first.id);
      await me.button("Show").click();
    }];
  for (const goBack of ways) {
    await tell("rise", {id: first.id});
    await goBack();
    await again.waitFor();
    await me.doesNotSee(DONE);
    await me.doesNotSee(first.patient);
    await takeOver(me, first, "Acknowledge at level CRITICAL");
  }
});

scenario("back to an alert that did not change", async (me) => {
  const [first, second] = [await tell("open"), await tell("open")];
  await me.open(first.id);
  await me.signIn();
  await takeOver(me, first);
  await me.open(second.id);
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  await quiet(me);
  const before = (await asked(ALERTS)).length;
  await me.open(first.id);
  await until(async () => (await asked(ALERTS)).length === before + 2, "the page did not ask for the alert");
  await me.card(first).getByText(DONE).waitFor();
  await me.card(first).getByText(first.patient).waitFor();
  await me.doesNotSee("This can be old");
});

scenario("back to an alert while the list does not load", async (me) => {
  const [first, second] = [await tell("open"), await tell("open")];
  const card = me.card(first);
  await me.open(first.id);
  await me.signIn();
  await takeOver(me, first);
  await me.open(second.id);
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  await quiet(me);
  await tell("rise", {id: first.id});
  await tell("fault", {path: ALERTS, mode: "hang"});
  await me.open(first.id);
  await card.getByText("This can be old").waitFor();
  await me.page.locator("body[data-busy]").waitFor();  // and no answer yet
  await me.doesNotSee(DONE);
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(first.id);
  await me.sees("The list did not load");
  await card.getByText("This can be old").waitFor();
  await me.doesNotSee(DONE);
  await shot(me.page, "old");
  await card.getByRole("button", {name: "Take over in my name"}).click();
  await card.getByText("Its level is CRITICAL now").waitFor();
  await takeOver(me, first, "Acknowledge at level CRITICAL");
  await quiet(me);  // the page looked again meanwhile, and that failed too
  await card.getByText(DONE).waitFor();
  await me.doesNotSee("This can be old");
}, {viewport: PHONE});

scenario("a press does not wait for the list", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const press = me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"});
  await press.waitFor();
  await tell("fault", {path: ALERTS, mode: "hang"});
  const before = (await asked(ALERTS)).length;
  await me.open(alert.id);
  await until(async () => (await asked(ALERTS)).length === before + 1, "the page did not ask for the list");
  await press.evaluate((one) => {
    one.click();
    one.click();
  });
  await me.card(alert).getByText(DONE).waitFor({timeout: 3000});
  assert.equal((await asked("/acknowledge")).length, 1);
  await until(async () => (await asked(ALERTS)).length === before + 2, "the list that was broken off was not asked for again");
  const other = await tell("open");  // and the address of another mail does not wait either
  await tell("fault", {path: ALERTS, mode: null});
  await me.open(other.id);
  await me.card(other).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await me.button("Sign out").click();
  await me.signIn();
});

scenario("a colleague took it over after a rise", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await takeOver(me, alert);
  await tell("rise", {id: alert.id});
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  await tell("fault", {path: ALERTS, mode: "hang"});
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is not resolved. Its level is CRITICAL now").waitFor();
  await card.getByText("If the alert is open, acknowledge it at this level").waitFor();  // as the service says it
  await card.getByText("Somebody may have acknowledged it").waitFor();
  await me.doesNotSee(NOBODY);
  await shot(me.page, "level-changed-at-resolve");
  await tell("fault", {path: ALERTS, mode: null});
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await card.getByText("not in your name").waitFor();
  await card.getByText(/^Acknowledged .* UTC/).waitFor();
  await me.doesNotSee(NOBODY);
  assert.equal((await look(`alert/${alert.id}`)).by, "second@test.invalid");
});

scenario("the page looks for itself how a changed alert is", async (me) => {
  const [mine, linked, other] = [await tell("open"), await tell("open"), await tell("open")];
  await me.open(mine.id);
  await me.signIn();
  // Resolve, after a colleague took it over at another level.
  await takeOver(me, mine);
  await tell("rise", {id: mine.id});
  await tell("acknowledge", {id: mine.id, by: "second@test.invalid"});
  await me.card(mine).getByRole("button", {name: "Resolve the alert"}).click();
  await me.card(mine).getByRole("button", {name: "Yes, resolve"}).click();
  await me.card(mine).getByText(/^Acknowledged .* UTC/).waitFor();
  await me.card(mine).getByText("The alert is not resolved. Its level is CRITICAL now").waitFor();
  assert.match(await me.page.evaluate(() => document.activeElement.textContent), /^The alert is not resolved/);
  await me.card(mine).getByRole("button", {name: "Resolve the alert"}).click();
  await me.card(mine).getByRole("button", {name: "Yes, resolve"}).click();
  await me.card(mine).getByText("The alert is resolved").waitFor();
  // Acknowledge at the old level, after somebody used the link at the new one.
  await tell("rise", {id: linked.id});
  const {path} = await tell("link", {id: linked.id});
  const used = await fetch(site + path, {method: "POST", body: new URLSearchParams({level: "CRITICAL"})});
  assert.equal(used.status, 200);
  await me.card(linked).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(linked).getByText("Its level is CRITICAL now").waitFor();
  await me.card(linked).getByText(/^Acknowledged .* UTC/).waitFor();
  assert.equal(await me.card(linked).getByText(NOBODY).count(), 0);
  await takeOver(me, linked, "Take over in my name");
  // Acknowledge at the old level, after a colleague did it at the new one: the answer does not name the level.
  await tell("rise", {id: other.id});
  await tell("acknowledge", {id: other.id, by: "second@test.invalid"});
  await me.card(other).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(other).getByText("not in your name").waitFor();
  await me.card(other).getByText("CRITICAL", {exact: true}).waitFor();
});

scenario("a level that was only chosen is no fact", async (me) => {
  const alert = await tell("open");
  await tell("rise", {id: alert.id});
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByRole("radio", {name: "HIGH"}).check();
  await card.getByRole("button", {name: "Acknowledge", exact: true}).click();
  await card.getByText("not in your name").waitFor();
  await card.getByText("HIGH is what you sent. The page has not checked it.").waitFor();
  await tell("fault", {path: ALERTS, mode: null});
  await me.page.clock.runFor(11_000);
  await me.button("Look again").click();
  await card.getByText("CRITICAL", {exact: true}).waitFor();
  await me.doesNotSee("is what you sent");
});

scenario("look again after a colleague acted", async (me) => {
  const [first, second, third] = [await tell("open"), await tell("open"), await tell("open")];
  await me.page.clock.install();
  await me.open(first.id);
  await me.signIn();
  for (const alert of [first, second, third]) await takeOver(me, alert);
  await tell("resolve", {id: first.id, by: "second@test.invalid"});
  await tell("resolve", {id: second.id, by: "second@test.invalid"});
  await tell("rise", {id: third.id});
  await tell("acknowledge", {id: third.id, by: "second@test.invalid"});
  await me.page.clock.runFor(11_000);
  await me.button("Look again").click();
  for (const gone of [first, second]) {
    await me.card(gone).getByText("This alert is not in the list any more").waitFor();
    await me.card(gone).getByText(gone.patient).waitFor();
    assert.equal(await me.card(gone).getByRole("button", {name: "Resolve the alert"}).count(), 0);
  }
  await me.card(first).getByText("If you got a newer mail about it").waitFor();
  await shot(me.page, "gone");
  await me.card(third).getByText("Somebody has acknowledged this alert").waitFor();  // it carries the name of the colleague
  await me.doesNotSee(third.patient);
  await me.doesNotSee(DONE);
  await me.card(first).getByRole("radio", {name: "HIGH"}).check();
  await me.card(first).getByRole("button", {name: "Acknowledge", exact: true}).click();
  await me.card(first).getByText("already resolved").waitFor();
});

scenario("look again between two steps", async (me) => {
  const alert = await tell("open");
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  await takeOver(me, alert);
  await tell("again", {id: alert.id});
  await me.card(alert).getByRole("button", {name: "Resolve the alert"}).click();
  await me.card(alert).getByRole("button", {name: "Yes, resolve"}).click();
  await me.card(alert).getByText("There was another crisis").waitFor();
  await me.page.clock.runFor(11_000);
  const before = (await asked(ALERTS)).length;
  await me.button("Look again").click();
  await until(async () => (await asked(ALERTS)).length === before + 2, "the page did not look again");
  await me.card(alert).getByRole("checkbox", {name: "I have looked at the patient after this crisis"}).check();
  await me.card(alert).getByRole("button", {name: "Yes, resolve"}).click();
  await me.card(alert).getByText("The alert is resolved").waitFor();
});

scenario("the acknowledged alerts at once", async (me) => {
  const [alert, open] = [await tell("open"), await tell("open")];
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  await me.open();
  await me.signIn();
  await me.card(open).waitFor();
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.button("Show acknowledged alerts").click();
  await me.sees("The list did not load");
  await me.button("Show acknowledged alerts").waitFor();  // still there: they are not on the page
  await tell("fault", {path: ALERTS, mode: null});
  await me.button("Show acknowledged alerts").click();
  await me.card(alert).waitFor();
  assert.equal(await me.button("Show acknowledged alerts").count(), 0);
});

scenario("back to an alert that was about to be resolved", async (me) => {
  const [first, second] = [await tell("open"), await tell("open")];
  const card = me.card(first);
  await me.page.clock.install();
  await me.open(first.id);
  await me.signIn();
  await takeOver(me, first);
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await me.open(second.id);
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  await me.page.clock.runFor(4000);
  await quiet(me);
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.page.clock.runFor(11_000);
  await me.button("Look again").click();
  await me.sees("The list did not load");
  await card.getByText("This can be old").waitFor();  // in the middle of the confirmation too, which stays
  await card.getByText("the service refuses, and the answer says how it is").waitFor();
  await card.getByRole("button", {name: "Yes, resolve"}).waitFor();
  await tell("rise", {id: first.id});
  await me.open(first.id);  // a newer mail: the clinician starts anew
  await card.getByText("This can be old").waitFor();
  await me.doesNotSee("Resolve this alert?");
  assert.equal(await card.getByRole("button", {name: "Yes, resolve"}).count(), 0);
  await me.page.clock.runFor(4000);
  await quiet(me);
  await card.getByText("This can be old").waitFor();
  await me.doesNotSee("Somebody has acknowledged this alert");  // it was the clinician, whose patient id is here
  await shot(me.page, "old-before-resolve");
  await card.getByRole("button", {name: "Take over in my name"}).click();
  await card.getByText("Its level is CRITICAL now").waitFor();
}, {viewport: PHONE});

scenario("back to an alert with a newer crisis while the list does not load", async (me) => {
  const alert = await tell("open");
  const card = me.card(alert);
  await me.open(alert.id);
  await me.signIn();
  await takeOver(me, alert);
  await tell("again", {id: alert.id});
  await tell("fault", {path: ALERTS, mode: "hang"});
  await me.open(alert.id);
  await card.getByText("This can be old").waitFor();
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("There was another crisis").waitFor();
  await me.doesNotSee("This can be old");  // this answer is new
  await me.open(alert.id);
  await card.getByText("This can be old").waitFor();
  await card.getByText("There was another crisis").waitFor();  // the list does not tell it, so it stays
  await card.getByRole("checkbox").check();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is resolved").waitFor();
});

scenario("an alert that left the list is old too when its address comes again", async (me) => {
  const alert = await tell("open");
  const card = me.card(alert);
  await me.open(alert.id);
  await me.signIn();
  await takeOver(me, alert);
  await tell("resolve", {id: alert.id, by: "second@test.invalid"});
  await me.open(alert.id);
  await card.getByText("This alert is not in the list any more").waitFor();
  await card.getByRole("radio", {name: "HIGH"}).check();
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(alert.id);
  await card.getByText("This can be old").waitFor();
  assert.equal(await card.getByRole("radio", {name: "HIGH"}).isChecked(), false);  // the newer mail can show another level
  await me.sees("The list did not load");
  await card.getByText("This can be old").waitFor();
  await tell("fault", {path: ALERTS, mode: null});
  await me.open(alert.id);
  await card.getByText("This can be old").waitFor({state: "hidden"});
  await card.getByText("This alert is not in the list any more").waitFor();
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(alert.id);
  await card.getByText("This can be old").waitFor();
  await chooseAndOpenAgain(me, alert);
});

/** The card says already that it can be old, so nothing but the choice tells the new card from the one before. */
async function chooseAndOpenAgain(me, alert) {
  const radio = me.card(alert).getByRole("radio", {name: "CRITICAL"});
  await quiet(me);
  await radio.check();
  await me.open(alert.id);
  await me.page.locator("body[data-busy]").waitFor();
  assert.equal(await radio.isChecked(), false, "the page shows a choice that it has forgotten");
  await quiet(me);
  assert.equal(await radio.isChecked(), false, "the page shows a choice that it has forgotten");
  const before = (await asked("/acknowledge")).length;
  await radio.check();
  await me.card(alert).getByRole("button", {name: "Acknowledge", exact: true}).click();
  await until(async () => (await asked("/acknowledge")).length === before + 1, "the choice was not sent");
  assert.deepEqual((await asked("/acknowledge")).at(-1).body, {level: "CRITICAL"});
}

scenario("the address of an unknown alert comes again and again while the list does not load", async (me) => {
  const unknown = {id: "00000000-0000-4000-8000-000000000009"};
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(unknown.id);
  await me.signIn();
  await me.sees("The list did not load");
  await me.open(unknown.id);
  await me.card(unknown).getByText("This can be old").waitFor();
  await chooseAndOpenAgain(me, unknown);
});

// --- The page looks by itself while the clinician does something -------------------------------------------------------------

/** Makes the page ask for the list by itself: `alert` was acknowledged by a colleague and is pressed here. */
async function pressSecond(me, alert) {
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  // On a slow machine the last list is old enough already, so the page asks at once. It must still be looking when we come back.
  await me.page.route(/status=open/, async (route) => {
    await new Promise((go) => setTimeout(go, 1500));
    await route.continue().catch(() => {});  // the page may have broken it off
  }, {times: 1});
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(alert).getByText("not in your name").waitFor();
  await me.page.locator("body[data-busy=list]").waitFor();
}
const lists = async () => (await asked(ALERTS)).length;

scenario("an id is typed while the page looks", async (me) => {
  const [first, second] = [await tell("open"), await tell("open")];
  const field = me.page.getByLabel("Alert id");
  await me.open(first.id);
  await me.signIn();
  await me.card(first).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await pressSecond(me, first);
  const before = await lists();
  await me.page.getByText("Another alert, by its id").click();
  await field.click();
  await me.page.keyboard.type(second.id.slice(0, 20));
  await quiet(me);
  assert.ok(await lists() > before, "the page did not look");
  await me.card(first).getByText(/^Acknowledged .* UTC/).waitFor();
  await me.page.keyboard.type(second.id.slice(20));
  assert.equal(await field.inputValue(), second.id);
  // The same while the answer to a press is on its way: the clinician hears it, and the field keeps the keys.
  let release;
  await me.page.route(/acknowledge$/, async (route) => {
    await new Promise((go) => { release = go; });
    await route.continue();
  });
  await me.card(second).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await field.fill("");
  await me.page.keyboard.type(second.id.slice(0, 20));
  release();
  await me.card(second).getByText(DONE).waitFor();
  await me.page.getByRole("status").getByText(`Alert ${ref(second)}: ${DONE}`).waitFor();
  await me.page.keyboard.type(second.id.slice(20));
  assert.equal(await field.inputValue(), second.id);
  await me.page.keyboard.press("Enter");  // now it is the clinician who asks, so the focus goes to the alert
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(second)}`}).waitFor();
  assert.ok(await me.card(second).evaluate((card) => card.contains(document.activeElement)));
});

// The answer to a press, when the clinician is somewhere else on the page by then. The card can be off the screen, so the line at
// the bottom has to say it, and the list that the page asks for next must not take it away.
const lineOf = (me, alert, text) => me.page.getByRole("status").getByText(`Alert ${ref(alert)}: ${text}`);

/** Holds the next request to `path` back until the function that this returns is called. */
async function heldBack(me, path) {
  let release;
  const open = new Promise((go) => { release = go; });
  await me.page.route(path, async (route) => {
    await open;
    await route.continue();
  }, {times: 1});
  return release;
}

/** The line can be read and does not lie over what the clinician uses. */
async function readable(me, line) {
  const at = await line.evaluate((one) => {
    const [text, used] = [one.getBoundingClientRect(), document.activeElement.getBoundingClientRect()];
    return {top: text.top, bottom: text.bottom, window: innerHeight, usedTop: used.top, usedBottom: used.bottom};
  });
  assert.ok(at.top >= 0 && at.bottom <= at.window && at.usedTop >= 0 && at.usedBottom <= at.top, JSON.stringify(at));
}

async function refusedWhileTyping(me, act, name, refused) {
  const [alert, , other] = [await tell("open"), await tell("open"), await tell("open")];
  const [card, field, line] = [me.card(alert), me.page.getByLabel("Alert id"), lineOf(me, alert, refused)];
  const said = lineOf(me, alert, "Open. Nobody has acknowledged it at this level.");  // what the next list says
  await me.open(alert.id);
  await me.signIn();
  if (act === "resolve") {
    await takeOver(me, alert);
    await card.getByRole("button", {name: "Resolve the alert"}).click();
  }
  await card.getByRole("button", {name}).waitFor();
  await tell("rise", {id: alert.id});
  const [release, before] = [await heldBack(me, new RegExp(`${act}$`)), await lists()];
  await card.getByRole("button", {name}).click();
  await me.page.getByText("Another alert, by its id").click();
  await field.click();
  await me.page.keyboard.type(other.id.slice(0, 20));
  await field.evaluate((one) => scrollBy(0, one.getBoundingClientRect().bottom - innerHeight + 4));  // where the line will be
  release();
  await line.waitFor();
  await me.page.locator("body[data-busy=list]").waitFor();
  assert.ok(await line.isVisible());  // while the page looks
  await readable(me, line);
  await shot(me.page, `refused-${act}`, false);
  await quiet(me);
  assert.ok(await lists() > before, "the page did not look");
  assert.ok(await line.isVisible());  // and after it
  await readable(me, line);
  await me.page.keyboard.type(other.id.slice(20));
  assert.equal(await field.inputValue(), other.id);
  // It stays while the clinician goes on with the other alert, and goes when they are at the card.
  await me.page.keyboard.press("Enter");
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(other)}`}).waitFor();
  await quiet(me);
  assert.ok(await said.isVisible());
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).focus();
  await said.waitFor({state: "hidden"});
}

scenario("an acknowledgement is refused while an id is typed", (me) => refusedWhileTyping(me, "acknowledge", "Acknowledge at level HIGH",
  "The alert is not acknowledged by you. Its level is CRITICAL now."), {viewport: PHONE});
scenario("a resolve is refused while an id is typed", (me) => refusedWhileTyping(me, "resolve", "Yes, resolve",
  "The alert is not resolved. Its level is CRITICAL now."), {viewport: PHONE});

scenario("another alert is pressed before the answer is there", async (me) => {
  const [alert, other] = [await tell("open"), await tell("open")];
  const [card, next] = [me.card(alert), me.card(other).getByRole("button", {name: "Acknowledge at level HIGH"})];
  const line = lineOf(me, alert, "The alert is acknowledged, but not in your name.");
  await me.open(other.id);
  await me.signIn();
  await next.waitFor();
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid"});
  const release = await heldBack(me, /acknowledge$/);
  await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await next.click();  // too early, so nothing happens
  release();
  await line.waitFor();
  await next.click();  // breaks the list off
  await me.card(other).getByText(DONE).waitFor();
  assert.ok(await line.isVisible());
  await quiet(me);
  assert.ok(await line.isVisible());
  // What the line says is as new as the card.
  await tell("rise", {id: alert.id});
  await new Promise((go) => setTimeout(go, 10_000));
  await me.button("Look again").click();
  await lineOf(me, alert, "Open. Nobody has acknowledged it at this level.").waitFor();
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).waitFor();
  await card.getByText("Level", {exact: true}).click();  // a tap that gives no focus to anything
  await lineOf(me, alert, "").waitFor({state: "hidden"});
}, {viewport: PHONE});

// With the list on 500 the alert of the first mail is in no list, and only its own card and the line say how it is.
async function otherMailBeforeTheRefusal(me, listed) {
  const [alert, other] = [await tell("open"), await tell("open")];
  const [card, name] = [me.card(alert), listed ? "Acknowledge at level HIGH" : "Acknowledge"];
  const line = lineOf(me, alert, "No proper answer came. Treat the alert as not acknowledged.");
  if (!listed) await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(alert.id);
  await me.signIn();
  if (!listed) await card.getByText("HIGH", {exact: true}).click();
  let answer;
  const due = new Promise((go) => { answer = go; });
  await me.page.route(/acknowledge$/, async (route) => {
    await due;
    await route.fulfill({status: 500, body: ""});
  }, {times: 1});
  await card.getByRole("button", {name, exact: true}).click();
  await me.page.evaluate((id) => { location.hash = id; }, other.id);  // the focus is still on the button
  answer();
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(other)}`}).waitFor();
  await quiet(me);
  // Once the list has the alert, the line says how it is there.
  const now = listed ? lineOf(me, alert, "Open. Nobody has acknowledged it at this level.") : line;
  assert.ok(await now.isVisible());
  await card.getByText("Alert id", {exact: true}).click();
  await now.waitFor({state: "hidden"});
  await card.getByRole("button", {name, exact: true}).waitFor();  // it can be pressed again
}

scenario("another mail before a refusal is there", (me) => otherMailBeforeTheRefusal(me, true), {viewport: PHONE});
scenario("another mail before a refusal is there, and no list loads", (me) => otherMailBeforeTheRefusal(me, false), {viewport: PHONE});

scenario("a refusal stays when another alert is looked for and no list loads", async (me) => {
  const [alert, other] = [await tell("open"), await tell("open")];
  const [card, field] = [me.card(alert), me.page.getByLabel("Alert id")];
  const line = lineOf(me, alert, "No proper answer came. Treat the alert as not acknowledged.");
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(alert.id);
  await me.signIn();
  await card.getByText("HIGH", {exact: true}).click();
  await me.page.getByText("Another alert, by its id").click();
  await me.page.route(/acknowledge$/, async (route) => {
    await field.fill(other.id);
    await route.fulfill({status: 500, body: ""});
  }, {times: 1});
  await card.getByRole("button", {name: "Acknowledge", exact: true}).click();
  await line.waitFor();
  await me.page.keyboard.press("Enter");
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(other)}`}).waitFor();
  await quiet(me);
  assert.ok(await line.isVisible() && await card.isVisible());
}, {viewport: PHONE});

scenario("a colleague acknowledges after a refusal", async (me) => {
  const [alert, other, third] = [await tell("open"), await tell("open"), await tell("open")];
  const field = me.page.getByLabel("Alert id");
  const goTo = async (one) => {
    await field.fill(one.id);
    await me.page.keyboard.press("Enter");
    await me.page.getByRole("heading", {name: `Crisis alert ${ref(one)}`}).waitFor();
    await quiet(me);
  };
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("rise", {id: alert.id});
  await me.page.getByText("Another alert, by its id").click();
  const release = await heldBack(me, /acknowledge$/);
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await field.click();
  release();
  await lineOf(me, alert, "The alert is not acknowledged by you").waitFor();
  await quiet(me);
  await goTo(other);
  await lineOf(me, alert, "Open. Nobody has acknowledged it at this level.").waitFor();
  await tell("acknowledge", {id: alert.id, by: "second@test.invalid", level: "CRITICAL"});
  await goTo(third);
  // Not a bare "Acknowledged", which reads as a late success of the press.
  await lineOf(me, alert, "Somebody has acknowledged this alert, but not in your name.").waitFor();
}, {viewport: PHONE});

scenario("an answer does not throw the page back to a field that was left", async (me) => {
  const alert = await tell("open");
  for (let count = 0; count < 6; count += 1) await tell("open");
  const field = me.page.getByLabel("Alert id");
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("rise", {id: alert.id});
  await me.page.getByText("Another alert, by its id").click();
  const release = await heldBack(me, /acknowledge$/);
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await field.click();
  await me.page.evaluate(() => scrollTo(0, 300));
  assert.ok(await field.evaluate((one) => one === document.activeElement && one.getBoundingClientRect().top > innerHeight));
  release();
  await lineOf(me, alert, "The alert is not acknowledged by you").waitFor();
  await quiet(me);
  assert.ok(await field.evaluate((one) => one === document.activeElement && one.getBoundingClientRect().top > innerHeight), "the page jumped");
}, {viewport: PHONE});

scenario("an answer in the line is not newer than the list", async (me) => {
  const [alert, other, third] = [await tell("open"), await tell("open"), await tell("open")];
  const field = me.page.getByLabel("Alert id");
  /** Presses the button of `one` and is in the field when the answer comes. */
  const pressAndType = async (one, name) => {
    const release = await heldBack(me, /acknowledge$/);
    await me.card(one).getByRole("button", {name}).click();
    await field.click();
    release();
  };
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await me.page.getByText("Another alert, by its id").click();
  await tell("rise", {id: alert.id});
  await tell("fault", {path: ALERTS, mode: "500"});
  await pressAndType(alert, "Acknowledge at level HIGH");
  await lineOf(me, alert, "The alert is not acknowledged by you. Its level is CRITICAL now. This can be old.").waitFor();
  await tell("fault", {path: ALERTS, mode: null});
  // A success is no news any more when the clinician goes on. Beside another alert it could be read as the answer about that one.
  await pressAndType(alert, "Acknowledge at level CRITICAL");
  await lineOf(me, alert, DONE).waitFor();
  await takeOver(me, other);
  assert.equal(await lineOf(me, alert, "").count(), 0);
  await tell("rise", {id: other.id});
  await tell("rise", {id: alert.id});
  await me.card(alert).getByRole("button", {name: "Resolve the alert"}).click();
  await me.card(alert).getByRole("button", {name: "Yes, resolve"}).click();
  await pressAndType(alert, "Acknowledge at level CRITICAL");
  await lineOf(me, alert, DONE).waitFor();
  await field.fill(third.id);
  await me.page.keyboard.press("Enter");
  await me.page.getByRole("heading", {name: `Crisis alert ${ref(third)}`}).waitFor();
  assert.equal(await lineOf(me, alert, "").count(), 0);
  // Signing out leaves no line either.
  await tell("rise", {id: third.id});
  await pressAndType(third, "Acknowledge at level HIGH");
  await lineOf(me, third, "The alert is not acknowledged by you").waitFor();
  await me.button("Sign out").click();
  await me.button("Sign in").waitFor();
  assert.equal(await lineOf(me, third, "").count(), 0);
}, {viewport: PHONE});

scenario("a wrong id is said also when the page looks at that moment", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await pressSecond(me, alert);
  await me.page.getByText("Another alert, by its id").click();
  await me.page.getByLabel("Alert id").fill("bce3ebbf");
  await me.button("Show").click();
  await me.sees("This is no alert id");
  const before = await lists();
  await until(async () => await lists() > before, "the page did not look");
  await quiet(me);
  await me.page.getByText("This is no alert id").waitFor({timeout: 500});
  await me.open("not-an-id");  // the notice about the id is replaced, and goes with a good address
  await me.sees("no valid alert id");
  await me.open(alert.id);
  await me.page.getByText("no valid alert id").waitFor({state: "hidden"});
});

scenario("an unknown alert is asked for by its id with the keyboard", async (me) => {
  const other = await tell("open");
  const unknown = {id: "00000000-0000-4000-8000-000000000009"};
  await me.open();
  await me.signIn();
  await me.card(other).waitFor();
  await me.page.getByText("Another alert, by its id").click();
  await me.page.getByLabel("Alert id").fill(unknown.id);
  await me.page.keyboard.press("Enter");
  await me.card(unknown).waitFor();
  assert.ok(await me.card(unknown).evaluate((card) => card.contains(document.activeElement)));
});

scenario("a level is chosen while the page looks", async (me) => {
  const other = await tell("open");
  const unknown = {id: "00000000-0000-4000-8000-000000000009"};
  const radio = me.card(unknown).getByRole("radio", {name: "CRITICAL"});
  await me.open(unknown.id);
  await me.signIn();
  await radio.waitFor();
  await pressSecond(me, other);
  const before = await lists();
  await radio.check();
  await quiet(me);
  assert.ok(await lists() > before, "the page did not look");
  assert.ok(await radio.isChecked());
  assert.ok(await radio.evaluate((one) => one === document.activeElement));
  // Also when the card changes meanwhile, because the list fails.
  await tell("rise", {id: other.id});
  await me.card(other).getByRole("button", {name: "Take over in my name"}).click();
  await me.card(other).getByText("Its level is CRITICAL now").waitFor();
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.sees("The list did not load");
  await me.card(unknown).getByText("The list did not load, so this page does not know the level").waitFor();
  assert.ok(await radio.isChecked());
  await me.card(unknown).getByRole("button", {name: "Acknowledge", exact: true}).click();
  await until(async () => (await asked("/acknowledge")).at(-1).path.includes(unknown.id), "it was not sent");
  assert.deepEqual((await asked("/acknowledge")).at(-1).body, {level: "CRITICAL"});
});

scenario("the box is ticked while the page looks", async (me) => {
  const [alert, other] = [await tell("open"), await tell("open")];
  const card = me.card(alert);
  const tick = card.getByRole("checkbox", {name: "I have looked at the patient after this crisis"});
  await me.open(alert.id);
  await me.signIn();
  await takeOver(me, alert);
  await tell("again", {id: alert.id});
  await card.getByRole("button", {name: "Resolve the alert"}).click();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("There was another crisis").waitFor();
  await pressSecond(me, other);
  const before = await lists();
  await tick.check();
  await me.page.evaluate((text) => {  // and the clinician copies the id of the patient
    const id = [...document.querySelectorAll(".id")].find((one) => one.textContent === text);
    getSelection().selectAllChildren(id);
  }, alert.patient);
  await quiet(me);
  assert.ok(await lists() > before, "the page did not look");
  assert.ok(await tick.isChecked());
  assert.ok(await tick.evaluate((one) => one === document.activeElement));
  assert.equal(await me.page.evaluate(() => getSelection().toString()), alert.patient);
  // A crisis after the one that was looked at needs another look, also when the box was ticked.
  await tell("again", {id: alert.id});
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await until(async () => (await asked("/resolve")).length === 2, "it was not sent");
  await card.getByRole("checkbox", {checked: false}).waitFor();
  await tick.check();
  await card.getByRole("button", {name: "Yes, resolve"}).click();
  await card.getByText("The alert is resolved").waitFor();
});

// --- A rise between the two answers of one list -----------------------------------------------------------------------------

/** The next question for the acknowledged alerts waits until `change` is done. */
async function betweenTheAnswers(me, change) {
  await me.page.route(/status=acknowledged/, async (route) => {
    await change();
    await route.continue();
  }, {times: 1});
}

scenario("the alert rises between the two answers of a list", async (me) => {
  const [mine, linked, shown] = [await tell("open"), await tell("open"), await tell("open")];
  await me.page.clock.install();
  await me.open(mine.id);
  await me.signIn();
  await takeOver(me, mine);
  await me.page.clock.runFor(4000);
  await betweenTheAnswers(me, () => tell("rise", {id: mine.id}));
  await me.open(mine.id);
  await me.card(mine).getByRole("button", {name: "Acknowledge at level CRITICAL"}).waitFor();
  await me.card(mine).getByText(NOBODY).waitFor();
  await me.doesNotSee(/probably resolved|It may be resolved/);
  // The first look at an alert that somebody acknowledged with the link.
  await tell("acknowledge", {id: linked.id, by: "second@test.invalid"});
  await tell("acknowledge", {id: shown.id, by: "second@test.invalid"});
  await me.button("Sign out").click();
  await betweenTheAnswers(me, () => tell("rise", {id: linked.id}));
  await me.open(linked.id);
  await me.signIn();
  await me.card(linked).getByRole("button", {name: "Acknowledge at level CRITICAL"}).waitFor();
  await me.doesNotSee(/probably resolved|It may be resolved/);
  // An alert that the page only shows does not vanish either.
  await me.page.clock.runFor(4000);
  await me.button("Show acknowledged alerts").click();
  await me.card(shown).waitFor();
  await me.page.clock.runFor(16_000);
  await betweenTheAnswers(me, () => tell("rise", {id: shown.id}));
  await me.button("Look again").click();
  await me.card(shown).getByRole("button", {name: "Acknowledge at level CRITICAL"}).waitFor();
});

scenario("an alert that is in no list costs no more requests", async (me) => {
  const alert = await tell("open");
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  await takeOver(me, alert);
  await tell("resolve", {id: alert.id, by: "second@test.invalid"});
  await me.page.clock.runFor(4000);
  await me.open(alert.id);
  await me.card(alert).getByText("This alert is not in the list any more").waitFor();
  await me.card(alert).getByText("somebody acknowledged it a moment ago").waitFor();  // the page does not know which
  await quiet(me);
  const before = await lists();
  await me.page.clock.pauseAt(await me.page.evaluate(() => Date.now() + 10));
  await me.open(alert.id);
  await me.page.clock.runFor(4000);  // three requests are followed by a longer pause than two
  assert.equal(await lists(), before);
  await me.page.clock.runFor(1000);
  await until(async () => await lists() === before + 3, "the page did not look again");
});

scenario("what to do next fits what the list says", async (me) => {
  const [linked, lost] = [await tell("open"), await tell("open")];
  await me.open(linked.id);
  await me.signIn();
  const use = async (alert) => {
    const {path} = await tell("link", {id: alert.id});
    assert.equal((await fetch(site + path, {method: "POST", body: new URLSearchParams({level: "CRITICAL"})})).status, 200);
  };
  const isMain = (alert, name) => me.card(alert).getByRole("button", {name}).evaluate((one) => one.className === "main");
  await me.card(linked).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("rise", {id: linked.id});
  await use(linked);
  await me.card(linked).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(linked).getByText("The alert is not acknowledged by you. Its level is CRITICAL now.").waitFor();
  await me.card(linked).getByText(/^Acknowledged .* UTC/).waitFor();
  await me.doesNotSee("Then acknowledge it at this level");
  await me.card(linked).getByText("Somebody has acknowledged this alert. If it was you, press the first button").waitFor();
  assert.ok(await isMain(linked, "Take over in my name"));
  await shot(me.page, "linked");
  // The answer to a press is lost, and the page finds the alert acknowledged.
  await tell("rise", {id: lost.id});
  await tell("fault", {path: ALERTS, mode: "hang"});
  await me.card(lost).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(lost).getByText("Its level is CRITICAL now").waitFor();
  await tell("fault", {path: `${lost.id}/acknowledge`, mode: "lose"});
  await me.card(lost).getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await me.card(lost).getByText("Treat the alert as not acknowledged").waitFor();
  await tell("fault", {path: ALERTS, mode: null});
  await me.open(lost.id);
  await me.card(lost).getByText(/^Acknowledged .* UTC/).waitFor();
  await me.doesNotSee("Treat the alert as not acknowledged");
  assert.equal(await me.card(lost).getByText("The alert is not acknowledged by you").count(), 0);  // perhaps it is
  assert.ok(await isMain(lost, "Take over in my name"));
  await tell("fault", {path: `${lost.id}/acknowledge`, mode: null});
  await takeOver(me, lost, "Take over in my name");
}, {viewport: PHONE});

// --- The sign-in -----------------------------------------------------------------------------------------------------------

scenario("a sign-in that fails", async (me) => {
  await me.open("not-an-id");
  await me.sees("no valid alert id");
  await me.givePassword("clinician", "wrong");
  await me.sees("email or the password is wrong");
  await shot(me.page, "wrong-password");
  assert.equal(await me.page.getByLabel("Password").inputValue(), "");
  await me.givePassword("nofactor");
  await me.sees("has no second factor yet");
  await me.givePassword();
  await me.giveCode("000000");
  await me.sees("code is wrong or was used");
  await me.button("Start again").click();
  await me.givePassword();
  await me.giveCode(RECOVERY_CODE);
  await me.button("Sign out").click();
  await me.sees("You are signed out");
  await me.givePassword("patient");
  await me.sees("This account cannot handle alerts");
  assert.equal(await me.button("Sign out").count(), 0);
  assert.deepEqual((await asked("/mfa/verify")).map((one) => Object.keys(one.body).sort()), [["code", "mfa_token"], ["mfa_token", "recovery_code"]]);
  assert.equal((await asked("/auth/logout")).length, 2);
});

scenario("the second factor is locked or the sign-in expired", async (me) => {
  await me.open();
  await me.givePassword();
  await tell("challenges", {are: "locked"});
  await me.giveCode();
  await me.sees("The second factor is locked for 15 minutes at most");
  await me.sees("link in the mail");
  await me.button("Sign in").waitFor();
  await tell("challenges", {are: "good"});
  await me.givePassword();
  await me.page.getByLabel("Code").waitFor();
  await tell("challenges", {are: "expired"});
  await me.giveCode();
  await me.sees("This sign-in has expired. Sign in again.");
  await me.button("Sign in").waitFor();
  await me.signIn();
});

scenario("the service wants a second factor", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  await tell("fault", {path: "/acknowledge", mode: "no-mfa"});
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.sees("You signed in without a second factor. The alert is not acknowledged.");
  assert.equal(await me.card(alert).count(), 0);
  assert.equal((await look(`alert/${alert.id}`)).status, "open");
});

scenario("the requests of the clinician are used up", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  const press = me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"});
  await press.waitFor();
  const [{bearer}] = await asked(ALERTS);
  const spend = () => fetch(`${stage}${ALERTS}?status=open`, {headers: {Authorization: `Bearer ${bearer}`}});
  for (let count = 0; (await spend()).status === 200; count += 1) assert.ok(count < 60, "there is no limit");
  await press.click();
  await me.card(alert).getByText("Too many requests. The alert is not acknowledged.").waitFor();
  await me.card(alert).getByText("Wait a minute, then press again.").waitFor();
  assert.equal((await look(`alert/${alert.id}`)).status, "open");
});

scenario("signing out empties every field", async (me) => {
  const typed = () => me.page.evaluate(() => [...document.querySelectorAll("input")].map((one) => one.value).join(""));
  await me.open();
  await me.givePassword();
  await me.page.getByLabel("Code").fill("12345");
  await me.button("Start again").click();
  assert.equal(await typed(), "");
  await me.signIn();
  await me.page.getByText("Another alert, by its id").click();
  await me.page.getByLabel("Alert id").fill("00000000-0000-4000-8000-000000000009");
  await me.button("Sign out").click();
  await me.sees("You are signed out");
  assert.equal(await typed(), "");
});

scenario("the session ends", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).waitFor();
  await tell("revoke");
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.sees("Your sign-in has ended. The alert is not acknowledged");
  assert.equal(await me.card(alert).count(), 0);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(alert).getByText(alert.patient).waitFor();
});

scenario("nobody touches the page", async (me) => {
  const alert = await tell("open");
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await me.card(alert).getByText(alert.patient).waitFor();
  await me.page.clock.runFor(4 * 60_000 + 2000);
  await me.sees("You will be signed out in a minute");
  await me.page.keyboard.press("Shift");
  await me.page.clock.runFor(3 * 60_000);
  await me.doesNotSee("You will be signed out in a minute");
  await me.page.clock.runFor(2 * 60_000 + 2000);
  await me.sees("signed out because nobody used the page");
  await me.doesNotSee(alert.patient);
  assert.ok(!(await me.page.content()).includes(alert.patient));
  await until(async () => (await asked("/auth/logout")).length === 1, "it did not sign out at the service");
});

scenario("the phone slept", async (me) => {
  const alert = await tell("open");
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).waitFor();
  const now = await me.page.evaluate(() => Date.now());
  await me.page.clock.pauseAt(now + 1000);
  await me.page.clock.setSystemTime(now + 8 * 60 * 60_000);  // no timer ran in between
  await me.page.keyboard.press("Shift");  // the first touch comes before any timer
  await me.sees("You are signed out");
  assert.equal(await me.card(alert).count(), 0);
});

scenario("signing out while an answer is due", async (me) => {
  const alert = await tell("open");
  await me.open(alert.id);
  await tell("fault", {path: "/mfa/verify", mode: "hang"});
  await me.givePassword();
  await me.giveCode();
  await until(async () => (await asked("/mfa/verify")).length === 1, "it was not sent");
  await me.button("Start again").click();
  await me.sees("Your last request had no answer yet");
  await tell("fault", {path: "/mfa/verify", mode: null});
  await me.signIn();
  await tell("fault", {path: "/acknowledge", mode: "hang"});
  await me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"}).click();
  await until(async () => (await asked("/acknowledge")).length === 1, "it was not sent");
  await me.button("Sign out").click();
  await me.sees("You are signed out");
  await me.sees("Your last request had no answer yet");
  await me.button("Sign in").waitFor();
  assert.equal(await me.card(alert).count(), 0);
  await until(async () => (await asked("/auth/logout")).length === 1, "it did not sign out at the service");
});

scenario("the token ends before the clinician does", async (me) => {
  const alert = await tell("open");
  await tell("tokens", {expires_in: 120});
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).waitFor();
  await me.page.clock.runFor(100_000);
  await me.sees("A sign-in lasts only a few minutes");
  await until(async () => (await asked("/auth/logout")).length === 1, "it did not sign out while the token was good");
});

// --- A service that does not answer ----------------------------------------------------------------------------------------

scenario("a slow and a broken service", async (me) => {
  const alert = await tell("open");
  await me.page.clock.install();
  await me.open(alert.id);
  await me.signIn();
  const press = me.card(alert).getByRole("button", {name: "Acknowledge at level HIGH"});
  await press.waitFor();
  await tell("fault", {path: "/acknowledge", mode: "hang"});
  await press.click();
  await press.click();  // a second press sends nothing
  await until(async () => (await asked("/acknowledge")).length === 1, "it was not sent");
  await me.page.clock.runFor(5000);
  await me.sees("Still waiting");
  await shot(me.page, "slow");
  await me.page.clock.runFor(20_000);
  await me.sees("Treat the alert as not acknowledged");
  assert.equal((await asked("/acknowledge")).length, 1);
  for (const mode of ["500", "html", "empty"]) {
    await tell("fault", {path: "/acknowledge", mode});
    const before = (await asked("/acknowledge")).length;
    await press.click();
    await until(async () => (await asked("/acknowledge")).length === before + 1, "it was not sent");
    await quiet(me);  // the text is on the page since the answer before
    await me.sees("Treat the alert as not acknowledged");
    assert.equal((await look(`alert/${alert.id}`)).status, "open", mode);
    await me.doesNotSee("You have taken this alert over");
  }
  await tell("fault", {path: "/acknowledge", mode: "lose"});  // it is stored, and only the answer is lost
  await press.click();
  await until(async () => (await look(`alert/${alert.id}`)).status === "acknowledged", "it was not stored");
  await quiet(me);
  await me.sees("Treat the alert as not acknowledged");
  await tell("fault", {path: "/acknowledge", mode: null});
  await press.click();
  await me.card(alert).getByText(alert.patient).waitFor();
});

scenario("the list does not load", async (me) => {
  const alert = await tell("open", {level: "CRITICAL"});
  await tell("fault", {path: ALERTS, mode: "500"});
  await me.open(alert.id);
  await me.signIn();
  const card = me.card(alert);
  await card.getByText("The list did not load").waitFor();
  await card.getByRole("radio", {name: "HIGH"}).check();
  await card.getByRole("button", {name: "Acknowledge", exact: true}).click();
  await card.getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();  // the answer names the real level
  await card.getByText(alert.patient).waitFor();
});

scenario("the sign-in does not work", async (me) => {
  await me.open();
  for (const mode of ["500", "html", "empty"]) {
    await tell("fault", {path: "/auth/login", mode});
    await me.givePassword();
    await me.sees("The sign-in does not work now");
    await me.sees("link in the mail");
  }
});

// --- How it looks and reads --------------------------------------------------------------------------------------------------

scenario("only the keyboard, on a phone", async (me) => {
  const alert = await tell("open", {level: "CRITICAL", categories: ["suicidal_ideation", "means_access", "hopelessness", "recent_loss"]});
  const keys = me.page.keyboard;
  const focused = () => me.page.evaluate(() => {
    const one = document.activeElement;
    const [box, style] = [one.getBoundingClientRect(), getComputedStyle(one)];
    return {name: one.textContent.trim() || one.id, seen: box.top >= 0 && box.bottom <= innerHeight, ring: style.outlineStyle !== "none"};
  });
  const tabTo = async (name) => {
    for (let count = 0; count < 25; count += 1) {
      await keys.press("Tab");
      const now = await focused();
      if (now.name === name) {
        assert.ok(now.seen && now.ring, `${name}: ${JSON.stringify(now)}`);
        return;
      }
    }
    assert.fail(`the Tab key never reached ${name}`);
  };
  await me.open(alert.id);
  await fits(me.page);
  await shot(me.page, "sign-in");
  await tabTo("email");
  await keys.type("clinician@test.invalid");
  await tabTo("password");
  await keys.type(PASSWORD);
  await keys.press("Enter");
  await me.page.getByLabel("Code").waitFor();
  await fits(me.page);
  await shot(me.page, "second-factor");
  assert.equal((await focused()).name, "code");  // where the clinician has to type next
  await keys.type("123 456");
  await keys.press("Enter");
  await me.card(alert).waitFor();
  await fits(me.page);
  await tabTo("Acknowledge at level CRITICAL");
  await keys.press("Enter");
  await me.card(alert).getByText(alert.patient).waitFor();
  assert.match((await focused()).name, /^You have taken this alert over/);  // a screen reader reads the outcome
  await fits(me.page);
  await tabTo("Resolve the alert");
  await keys.press("Space");
  await tabTo("Yes, resolve");
  await keys.press("Enter");
  await me.card(alert).getByText("The alert is resolved").waitFor();
}, {viewport: PHONE});

scenario("names and contrast", async (me) => {
  const alert = await tell("open");
  for (const colorScheme of ["light", "dark"]) {
    await me.page.emulateMedia({colorScheme});
    await me.open(alert.id);
    await contrast(me.page);
    await me.signIn();
    const card = me.card(alert);
    await card.waitFor();
    await contrast(me.page);
    if (colorScheme === "light") {
      await card.getByRole("button", {name: "Acknowledge at level HIGH"}).click();
    } else {
      await card.getByRole("button", {name: "Take over in my name"}).click();
    }
    await card.getByText(alert.patient).waitFor();
    await card.getByRole("button", {name: "Resolve the alert"}).click();
    await contrast(me.page);
    await shot(me.page, `resolve-${colorScheme}`);
    await me.button("Sign out").click();
    await me.button("Sign in").waitFor();
    for (const field of await me.page.locator("input:visible").all()) {
      const box = await field.boundingBox();
      assert.ok(box.height >= 44, "a field is too small for a thumb");
    }
  }
}, {viewport: PHONE});

scenario("a value is text and never markup", async (me) => {
  const trap = "<img src=x onerror=document.title='owned'>";
  const alert = await tell("open", {categories: [trap]});
  await me.open(alert.id);
  await me.signIn();
  await me.card(alert).getByText(trap.replaceAll("_", " ")).waitFor();
  assert.equal(await me.page.locator("img").count(), 0);
  assert.notEqual(await me.page.title(), "owned");
});

scenario("many alerts and an impatient clinician", async (me) => {
  for (let count = 0; count < 12; count += 1) {
    await tell("open");
  }
  const alert = await tell("open", {level: "CRITICAL"});
  await me.open();
  await me.signIn();
  await me.card(alert).waitFor();
  assert.equal(await me.page.getByRole("article").count(), 13);
  await shot(me.page, "many");
  const before = (await look("asked")).length;
  for (let count = 0; count < 70; count += 1) {
    await me.button("Look again").click();
  }
  await me.sees("Wait a moment");
  assert.ok((await look("asked")).length - before <= 3, "the list used up the requests of the clinician");
  await me.card(alert).getByRole("button", {name: "Acknowledge at level CRITICAL"}).click();
  await me.card(alert).getByText(alert.patient).waitFor();
});

// ---------------------------------------------------------------------------------------------------------------------------

async function until(check, otherwise) {
  for (const ends = Date.now() + 8000; !(await check());) {
    assert.ok(Date.now() < ends, otherwise);
    await new Promise((go) => setTimeout(go, 50));
  }
}

async function shot(page, name, fullPage = true) {
  if (process.env.ALERT_PAGE_SHOTS) {
    const width = page.viewportSize().width;
    await page.screenshot({path: `${process.env.ALERT_PAGE_SHOTS}/${name}-${width}.png`, fullPage});
  }
}

async function fits(page) {
  const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert.ok(wide <= 0, `the page is ${wide} px too wide for a phone`);
}

/** Every visible text has the contrast of WCAG AA against the first background behind it. */
async function contrast(page) {
  const weak = await page.evaluate(() => {
    const rgb = (color) => color.match(/[\d.]+/g).map(Number);
    const light = ([r, g, b]) => [r, g, b].map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const behind = (one) => {
      for (let at = one; at; at = at.parentElement) {
        const color = rgb(getComputedStyle(at).backgroundColor);
        if (color.length < 4 || color[3] === 1) return color;
      }
      return [255, 255, 255];
    };
    return [...document.querySelectorAll("body *")].filter((one) => one.checkVisibility()
      && [...one.childNodes].some((child) => child.nodeType === 3 && child.data.trim())).flatMap((one) => {
      const [a, b] = [light(rgb(getComputedStyle(one).color)), light(behind(one))];
      const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      return ratio < 4.5 ? [`${one.tagName} "${one.textContent.trim().slice(0, 30)}" ${ratio.toFixed(2)}`] : [];
    });
  });
  assert.deepEqual(weak, []);
}

(async () => {
  const {run, options} = scenarios.get(wanted);
  const browser = await chromium.launch();
  const complaints = [];
  try {
    const context = await browser.newContext({viewport: options.viewport ?? {width: 1280, height: 800}, locale: "en-US",
                                              timezoneId: "America/New_York"});
    context.setDefaultTimeout(10_000);
    const page = await context.newPage();
    page.on("pageerror", (error) => complaints.push(String(error)));
    page.on("console", (line) => {
      // The browser itself writes a line for each refusal of a service. One of the policy or of the script is a fault.
      if (line.type() === "error" && !line.text().startsWith("Failed to load resource")) complaints.push(line.text());
    });
    try {
      await run(new Clinician(page));
      assert.deepEqual(complaints, []);
    } catch (error) {
      const text = page.isClosed() ? "" : await page.locator("body").innerText().catch(() => "");
      console.error(`${error.stack}\n--- complaints: ${JSON.stringify(complaints)}\n--- on the page:\n${text}`);
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
})();
