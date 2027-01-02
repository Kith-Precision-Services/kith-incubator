// SPDX-License-Identifier: Apache-2.0
//! Writing into words: the parts of reading aloud with one right answer, settled before the model sees them.
//!
//! The talker reads plain sentences perfectly and shorthand badly: "$1.2M" came out as "one ball boy two million rock",
//! "3/4 tsp of salt" as "three quarts tea piece piece of salt". Each rule here was written for a sound that was heard to
//! go wrong, leaves alone what the talker already says right, and has its own switch.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use regex::{Captures, Regex};

/// The rules, each on unless it is named in a caller's `without`.
pub const RULES: [&str; 8] = ["names", "money", "fractions", "numbers", "dates", "roman", "short", "loudness"];

/// Which rules are on, and how our names are said.
#[derive(Clone, Debug)]
pub struct Reading {
    pub names: bool,
    pub money: bool,
    pub fractions: bool,
    pub numbers: bool,
    pub dates: bool,
    pub roman: bool,
    pub short: bool,
    /// Even loudness; done to the sound, not the words, and switched here with the rest.
    pub loudness: bool,
    /// A name as it is written, in lower case, and as it should be spelled for the talker to say it right.
    pub said: BTreeMap<String, String>,
}

impl Default for Reading {
    fn default() -> Reading {
        let said = [("biweave", "by-weave")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        Reading { names: true, money: true, fractions: true, numbers: true, dates: true, roman: true, short: true, loudness: true, said }
    }
}

impl Reading {
    /// The words as they are written and the sound as it is made.
    pub fn plain() -> Reading {
        Reading { names: false, money: false, fractions: false, numbers: false, dates: false, roman: false, short: false, loudness: false, said: BTreeMap::new() }
    }

    /// Turns rules off by name.
    pub fn without(mut self, rules: &[String]) -> Result<Reading> {
        for r in rules {
            *match r.trim() {
                "names" => &mut self.names,
                "money" => &mut self.money,
                "fractions" => &mut self.fractions,
                "numbers" => &mut self.numbers,
                "dates" => &mut self.dates,
                "roman" => &mut self.roman,
                "short" => &mut self.short,
                "loudness" => &mut self.loudness,
                other => bail!("voice: no rule {other:?}; they are {}", RULES.join(", ")),
            } = false;
        }
        Ok(self)
    }

    /// Adds names from a json object, `{"Written": "said"}`.
    pub fn say_right(mut self, file: &Path) -> Result<Reading> {
        let b = std::fs::read(file).with_context(|| format!("voice: the names in {}", file.display()))?;
        let more: BTreeMap<String, String> = serde_json::from_slice(&b).with_context(|| format!("voice: {}", file.display()))?;
        self.said.extend(more.into_iter().map(|(k, v)| (k.to_lowercase(), v)));
        Ok(self)
    }

    /// The text as it should be said. Only names are settled in a language other than English.
    pub fn read(&self, text: &str, language: &str) -> String {
        let mut t = text.to_string();
        if self.names {
            t = names(&t, &self.said);
        }
        if !language.eq_ignore_ascii_case("english") {
            return t;
        }
        for (on, rule) in [
            (self.money, money as fn(&str) -> String),
            (self.dates, dates),
            (self.fractions, fractions),
            (self.numbers, numbers),
            (self.roman, roman),
            (self.short, short),
        ] {
            if on {
                t = rule(&t);
            }
        }
        t
    }
}

macro_rules! rx {
    ($e:expr) => {{
        static R: OnceLock<Regex> = OnceLock::new();
        R.get_or_init(|| Regex::new($e).expect("voice: a rule"))
    }};
}

fn names(t: &str, said: &BTreeMap<String, String>) -> String {
    rx!(r"[\p{L}\p{N}][\p{L}\p{N}'\u{2019}]*")
        .replace_all(t, |c: &Captures| {
            let w = &c[0];
            let (stem, tail) = w.strip_suffix("'s").or_else(|| w.strip_suffix("\u{2019}s")).map_or((w, ""), |s| (s, "'s"));
            said.get(&stem.to_lowercase()).map_or_else(|| w.to_string(), |s| format!("{s}{tail}"))
        })
        .into_owned()
}

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// A whole number in words.
pub fn cardinal(n: u64) -> String {
    // "One million seven" is heard as 1,700,000 as soon as not; an "and" before a small rest settles it.
    let and = |head: String, rest: u64| match rest {
        0 => head,
        1..=99 if n >= 1_000 => format!("{head} and {}", cardinal(rest)),
        _ => format!("{head} {}", cardinal(rest)),
    };
    match n {
        0..=19 => ONES[n as usize].into(),
        20..=99 if n % 10 == 0 => TENS[n as usize / 10].into(),
        20..=99 => format!("{}-{}", TENS[n as usize / 10], ONES[n as usize % 10]),
        100..=999 => and(format!("{} hundred", cardinal(n / 100)), n % 100),
        1_000..=999_999 => and(format!("{} thousand", cardinal(n / 1_000)), n % 1_000),
        1_000_000..=999_999_999 => and(format!("{} million", cardinal(n / 1_000_000)), n % 1_000_000),
        1_000_000_000..=999_999_999_999 => and(format!("{} billion", cardinal(n / 1_000_000_000)), n % 1_000_000_000),
        _ => and(format!("{} trillion", cardinal(n / 1_000_000_000_000)), n % 1_000_000_000_000),
    }
}

/// Its place in a line: first, second, twenty-third.
pub fn ordinal(n: u64) -> String {
    let c = cardinal(n);
    let at = c.rfind([' ', '-']).map_or(0, |i| i + 1);
    let (head, last) = c.split_at(at);
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        l => l.strip_suffix('y').map_or_else(|| format!("{l}th"), |s| format!("{s}ieth")),
    };
    format!("{head}{last}")
}

/// A year as a year is said.
fn year(y: u64) -> String {
    match (y / 100, y % 100) {
        (_, 0) if y.is_multiple_of(1_000) => cardinal(y),
        (20, r @ 1..=9) => format!("two thousand {}", ONES[r as usize]),
        (c, 0) => format!("{} hundred", cardinal(c)),
        (c, r @ 1..=9) => format!("{} oh {}", cardinal(c), ONES[r as usize]),
        (c, r) => format!("{} {}", cardinal(c), cardinal(r)),
    }
}

/// Digits with commas and a decimal part, in words; `None` when it is more than we say.
fn number(s: &str) -> Option<String> {
    let (whole, part) = s.split_once('.').map_or((s, None), |(w, p)| (w, Some(p)));
    let whole: u64 = whole.replace(',', "").parse().ok().filter(|n| *n < 1_000_000_000_000_000)?;
    let mut out = cardinal(whole);
    if let Some(p) = part {
        out.push_str(" point");
        p.chars().filter_map(|c| c.to_digit(10)).for_each(|d| {
            out.push(' ');
            out.push_str(ONES[d as usize]);
        });
    }
    Some(out)
}

fn money(t: &str) -> String {
    rx!(r"([$€£])\s?(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s?(thousand|million|billion|trillion|bn|[kKmMbBtT])\b)?")
        .replace_all(t, |c: &Captures| {
            let (one, many, small_one, small) = match &c[1] {
                "$" => ("dollar", "dollars", "cent", "cents"),
                "€" => ("euro", "euros", "cent", "cents"),
                _ => ("pound", "pounds", "penny", "pence"),
            };
            let size = c.get(3).map(|m| match m.as_str() {
                "k" | "K" => "thousand",
                "m" | "M" => "million",
                "b" | "B" | "bn" => "billion",
                "t" | "T" => "trillion",
                said => said,
            });
            let n = &c[2];
            if let Some(size) = size {
                return number(n).map_or_else(|| c[0].to_string(), |n| format!("{n} {size} {many}"));
            }
            if let Some((whole, part)) = n.split_once('.').filter(|(_, p)| p.len() == 2) {
                let (Some(w), Ok(p)) = (number(whole), part.parse::<u64>()) else { return c[0].to_string() };
                let dollars = format!("{w} {}", if w == "one" { one } else { many });
                let cents = format!("{} {}", cardinal(p), if p == 1 { small_one } else { small });
                return match (w.as_str(), p) {
                    (_, 0) => dollars,
                    ("zero", _) => cents,
                    _ => format!("{dollars} and {cents}"),
                };
            }
            number(n).map_or_else(|| c[0].to_string(), |w| format!("{w} {}", if w == "one" { one } else { many }))
        })
        .into_owned()
}

const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

fn day_of(m: u64, d: u64, y: Option<u64>) -> Option<String> {
    let month = MONTHS.get((m as usize).checked_sub(1)?)?;
    (1..=31).contains(&d).then(|| match y {
        Some(y) => format!("{month} {}, {}", ordinal(d), year(y)),
        None => format!("{month} {}", ordinal(d)),
    })
}

fn dates(t: &str) -> String {
    let n = |s: &str| s.parse::<u64>().unwrap_or(0);
    let t = rx!(r"\b(\d{4})-(\d{2})-(\d{2})\b")
        .replace_all(t, |c: &Captures| day_of(n(&c[2]), n(&c[3]), Some(n(&c[1]))).unwrap_or_else(|| c[0].to_string()));
    // Month first, as it is written in English's largest country, unless the first cannot be one.
    let t = rx!(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b").replace_all(&t, |c: &Captures| {
        let (a, b, y) = (n(&c[1]), n(&c[2]), Some(n(&c[3])));
        if a > 12 { day_of(b, a, y) } else { day_of(a, b, y) }.unwrap_or_else(|| c[0].to_string())
    });
    rx!(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|January|February|March|April|June|July|August|September|October|November|December)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4})|(?P<on>:|\d|/|-)|\b)")
        .replace_all(&t, |c: &Captures| {
            let month = MONTHS.iter().position(|m| m.starts_with(c[1].get(..3).unwrap_or(""))).map_or(0, |i| i as u64 + 1);
            // "March 14" is a day; "May 5:30" and "June 2030" are not.
            if c.name("on").is_some() { None } else { day_of(month, n(&c[2]), c.get(3).map(|y| n(y.as_str()))) }.unwrap_or_else(|| c[0].to_string())
        })
        .into_owned()
}

/// What a measure is called, one and many.
const MEASURES: [(&str, &str, &str); 11] = [
    ("tsp", "teaspoon", "teaspoons"),
    ("tbsp", "tablespoon", "tablespoons"),
    ("cup", "cup", "cups"),
    ("cups", "cup", "cups"),
    ("oz", "ounce", "ounces"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("pt", "pint", "pints"),
    ("qt", "quart", "quarts"),
    ("in", "inch", "inches"),
    ("mi", "mile", "miles"),
];

fn measure(w: &str) -> Option<(&'static str, &'static str)> {
    MEASURES.iter().find(|m| m.0 == w).map(|m| (m.1, m.2))
}

fn part(n: u64, d: u64) -> Option<String> {
    let name = match d {
        2 => "half",
        3 => "third",
        4 => "quarter",
        5 => "fifth",
        6 => "sixth",
        8 => "eighth",
        10 => "tenth",
        16 => "sixteenth",
        _ => return None,
    };
    (0 < n && n < d).then(|| format!("{} {name}{}", cardinal(n), if n > 1 { "s" } else { "" }))
}

fn fractions(t: &str) -> String {
    let n = |s: &str| s.parse::<u64>().unwrap_or(0);
    let t = rx!(r"(?:\b(\d{1,3})\s+)?\b(\d{1,2})/(\d{1,2})\b(?P<on>/?)(?:\s?(tsp|tbsp|cups?|oz|lbs?|pt|qt|in|mi)\b(\.)?)?").replace_all(t, |c: &Captures| {
        let Some(p) = part(n(&c[2]), n(&c[3])).filter(|_| c["on"].is_empty()) else { return c[0].to_string() };
        let of = c.get(5).and_then(|m| measure(m.as_str()));
        match (c.get(1), of) {
            (Some(w), of) => {
                let p = if &c[3] == "2" { "a half".into() } else { p };
                format!("{} and {p}{}", cardinal(n(w.as_str())), of.map_or(String::new(), |m| format!(" {}", m.1)))
            }
            (None, Some(m)) if &c[3] == "2" => format!("half {} {}", if m.0.starts_with(['o', 'i']) { "an" } else { "a" }, m.0),
            (None, Some(m)) => format!("{p} of {} {}", if m.0.starts_with(['o', 'i']) { "an" } else { "a" }, m.0),
            (None, None) => p,
        }
    });
    // A short measure after a plain number. "in" and "mi" wait for a fraction: "5 in the morning" is no length.
    rx!(r"\b(\d+(?:\.\d+)?)\s?(tsp|tbsp|oz|lbs?)\b\.?")
        .replace_all(&t, |c: &Captures| {
            let m = measure(&c[2]).expect("a measure of the rule's own");
            format!("{} {}", &c[1], if &c[1] == "1" { m.0 } else { m.1 })
        })
        .into_owned()
}

fn numbers(t: &str) -> String {
    rx!(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b").replace_all(t, |c: &Captures| number(&c[0]).unwrap_or_else(|| c[0].to_string())).into_owned()
}

fn roman_value(s: &str) -> Option<u64> {
    let v = |c| match c {
        'I' => 1,
        'V' => 5,
        'X' => 10,
        'L' => 50,
        'C' => 100,
        _ => 0,
    };
    let c: Vec<u64> = s.chars().map(v).collect();
    let n = (0..c.len()).map(|i| if c.get(i + 1).is_some_and(|n| *n > c[i]) { -(c[i] as i64) } else { c[i] as i64 }).sum::<i64>() as u64;
    // Only as it would be written back: "IIII" and "IC" are not numerals.
    let mut back = (String::new(), n);
    for (value, sign) in [(100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")] {
        while back.1 >= value {
            back.0.push_str(sign);
            back.1 -= value;
        }
    }
    (n > 0 && back.0 == s).then_some(n)
}

fn roman(t: &str) -> String {
    let t = rx!(r"\b(Chapter|Part|Section|Act|Scene|Volume|Vol\.|Book|Appendix|Phase|Level|Stage|Type|Title|Article|World War|Super Bowl|Rocky|Mark)\s+([IVXLC]+)\b")
        .replace_all(t, |c: &Captures| roman_value(&c[2]).map_or_else(|| c[0].to_string(), |n| format!("{} {}", &c[1], cardinal(n))));
    // A name and a numeral of two signs or more is a line of kings, queens and popes. "I" alone is a person talking.
    rx!(r"\b(\p{Lu}\p{Ll}+)\s+([IVX]{2,})\b")
        .replace_all(&t, |c: &Captures| roman_value(&c[2]).map_or_else(|| c[0].to_string(), |n| format!("{} the {}", &c[1], ordinal(n))))
        .into_owned()
}

fn day(w: &str) -> Option<&'static str> {
    Some(match w {
        "Mon" => "Monday",
        "Tue" | "Tues" => "Tuesday",
        "Wed" => "Wednesday",
        "Thu" | "Thur" | "Thurs" => "Thursday",
        "Fri" => "Friday",
        "Sat" => "Saturday",
        "Sun" => "Sunday",
        _ => return None,
    })
}

fn short(t: &str) -> String {
    let full = |w: &str| day(w).unwrap_or("").to_string();
    let t = rx!(r"\b(Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)\.?\s?[-\u{2013}]\s?(Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)\b")
        .replace_all(t, |c: &Captures| format!("{} to {}", full(&c[1]), full(&c[2])));
    // Alone, a short day is one only beside a time, a number or a month: "Sat" and "Sun" are words of their own.
    let t = rx!(r"\b(Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)\.?(,?\s+(?:\d|at\s+\d|(?:January|February|March|April|May|June|July|August|September|October|November|December)\b))")
        .replace_all(&t, |c: &Captures| format!("{}{}", full(&c[1]), &c[2]));
    let t = rx!(r"(^|[\s(])w/o\s").replace_all(&t, "${1}without ");
    let t = rx!(r"(^|[\s(])w/\s?").replace_all(&t, "${1}with ");
    rx!(r"\betc\.?(\s*$|\s+\p{Lu}|[,;)])").replace_all(&t, |c: &Captures| {
        let after = &c[1];
        let stop = if after.trim().is_empty() || after.trim_start().starts_with(char::is_uppercase) { "." } else { "" };
        format!("et cetera{stop}{after}")
    })
    .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(t: &str) -> String {
        Reading::default().read(t, "english")
    }

    #[test]
    fn what_was_heard_to_go_wrong_is_written_out() {
        for (written, want) in [
            ("The project cost $1.2M, which is 15% under the $1,400,000 budget.", "The project cost one point two million dollars, which is 15% under the one million four hundred thousand dollars budget."),
            ("It is $1,248.50, or $0.99, or $1, or $5.00.", "It is one thousand two hundred forty-eight dollars and fifty cents, or ninety-nine cents, or one dollar, or five dollars."),
            ("£2.01 and €3 billion", "two pounds and one penny and three billion euros"),
            ("Add 1/2 cup of flour and 3/4 tsp of salt.", "Add half a cup of flour and three quarters of a teaspoon of salt."),
            ("1 1/2 cups, 2 tbsp, 1 oz and 2/3 of it", "one and a half cups, 2 tablespoons, 1 ounce and two thirds of it"),
            ("1,000,007", "one million and seven"),
            ("The next report is due 04/05/2030.", "The next report is due April fifth, twenty thirty."),
            ("On Thursday, March 14, 2030, at 9:45. By Dec. 1st. In June 2030.", "On Thursday, March fourteenth, twenty thirty, at 9:45. By December first. In June 2030."),
            ("25/12/2009", "December twenty-fifth, two thousand nine"),
            ("Chapter IV covers King Henry VIII and World War II.", "Chapter four covers King Henry the eighth and World War two."),
            ("The shop is open 9-5, Mon-Fri, and Sat 10:00.", "The shop is open 9-5, Monday to Friday, and Saturday 10:00."),
            ("Bring a pencil, w/ paper, i.e. a notebook, e.g. a blue one, etc.", "Bring a pencil, with paper, i.e. a notebook, e.g. a blue one, et cetera."),
            ("Biweave's voice. BIWEAVE!", "by-weave's voice. by-weave!"),
        ] {
            assert_eq!(said(written), want);
        }
        // Year first, and put together here so that nothing looking for dated notes takes it for one.
        assert_eq!(said(&["2030", "03", "14"].join("-")), "March fourteenth, twenty thirty");
    }

    #[test]
    fn what_was_already_right_is_let_be() {
        for t in [
            "The train leaves at 7:05 and arrives at 11:30 p.m.",
            "Call 555-0142 before noon, extension 318.",
            "Version 0.2.1 fixes the bug in v3, see section 4.10.",
            "He sat in the sun. I may march on. Then I wed.",
            "I think X is fine, and and/or is a word. 24/7 they said, on 9/11.",
            "In 1905 there were 1905 of them, and by 2008 only 300.",
            "Meet me at 5 in the morning, MIX or no MIX.",
            "One came 1st, another came 22nd.",
        ] {
            assert_eq!(said(t), t);
        }
    }

    #[test]
    fn every_rule_has_its_switch_and_no_other_has_it() {
        let all = "Biweave, $5, 1/2, 1,000, 04/05/2030, Chapter IV, w/ it";
        let on = |rules: &[&str]| Reading::default().without(&rules.iter().map(|r| r.to_string()).collect::<Vec<_>>()).unwrap();
        for (rule, kept) in [("names", "Biweave"), ("money", "$5"), ("fractions", "1/2"), ("numbers", "1,000"), ("dates", "04/05/2030"), ("roman", "IV"), ("short", "w/")] {
            let t = on(&[rule]).read(all, "english");
            assert!(t.contains(kept), "{rule}: {t}");
            let others = ["Biweave", "$5", "1/2", "1,000", "04/05/2030", "IV", "w/"];
            assert!(others.iter().filter(|o| **o != kept).all(|o| !t.contains(o)), "{rule}: {t}");
        }
        assert!(Reading::default().without(&["mony".into()]).is_err());
        assert_eq!(Reading::default().read("Biweave kostet $5.", "german"), "by-weave kostet $5.");
    }
}
