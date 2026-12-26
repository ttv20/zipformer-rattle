//! Phrases that a search prefers, such as names of contacts: a path gains for each letter of theirs that it writes, and
//! gives it back if it then writes something else.
//!
//! They are compared by letters, not by tokens, so that it doesn't matter how the model splits them. A phrase
//! matches whole words, and its first word may have up to two of the letters that Hebrew puts before a name. A sign
//! ends a word, also an apostrophe or a quote within it, unless the phrase goes on with the same sign.

/// The gain for a letter of a phrase of weight 1, as a log probability.
const GAIN: f32 = 0.7;
const PREFIXES: &str = "ושלהבמכ";
/// How many phrases a path may be in the middle of. More than two are rare.
const MOST: usize = 4;
/// With more, a phrase would come whatever the sound is.
const HEAVIEST: f32 = 10.0;

/// Where a letter leads. The nodes are by depth, and those that go on from node i are `first` of i to `first` of i + 1.
struct Node {
    letter: char,
    first: u32,
    /// The gain up to here, of the best phrase that passes here, and of the one that ends here, or 0
    gain: f32,
    whole: f32,
}

pub struct Phrases {
    nodes: Vec<Node>,
}

/// What a path has of the phrases. Paths with the same text have the same.
#[derive(Clone, Copy)]
pub(crate) struct Follow {
    /// The nodes that the last letters lead to, and what was gained for good since each one's phrase began
    at: [(u32, f32); MOST],
    count: usize,
    /// At the start of a word: how many more letters may come before a phrase. Below 0 elsewhere.
    prefix: i32,
    /// Right after a space
    space: bool,
    /// What whole phrases gained
    kept: f32,
}

impl Default for Follow {
    fn default() -> Follow {
        Follow { at: [(0, 0.0); MOST], count: 0, prefix: 2, space: true, kept: 0.0 }
    }
}

/// A letter or a sign as phrases have it, ' ' for what is between words, or none for what isn't seen: Hebrew's points and
/// the marks of a text's direction, which names of contacts often have.
fn plain(c: char) -> Option<char> {
    match c {
        '\u{2581}' | '-' | '\u{5BE}' | '\u{2013}' => Some(' '),
        '\u{5F3}' | '\u{2019}' => Some('\''),
        '\u{5F4}' | '\u{201D}' => Some('"'),
        '\u{591}'..='\u{5C7}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}' => None,
        _ if c.is_whitespace() => Some(' '),
        _ => c.to_lowercase().next(),
    }
}

impl Phrases {
    /// Of texts and their weights. Those without a letter or with a weight that isn't above 0 are left out.
    pub fn new<'a>(phrases: impl Iterator<Item = (&'a str, f32)>) -> Phrases {
        let mut all: Vec<(Vec<char>, f32)> = Vec::new();
        for (text, weight) in phrases {
            let text: String = text.chars().filter_map(plain).collect();
            let letters: Vec<char> = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
            if weight > 0.0 && letters.iter().any(|c| c.is_alphanumeric()) {
                all.push((letters, weight.min(HEAVIEST) * GAIN));
            }
        }
        all.sort_by(|a, b| a.0.cmp(&b.0));
        let mut nodes = vec![Node { letter: ' ', first: 0, gain: 0.0, whole: 0.0 }];
        // For each node, the phrases that pass there.
        let mut ranges = vec![(0, all.len(), 0)];
        let mut n = 0;
        while n < ranges.len() {
            let (from, to, depth) = ranges[n];
            nodes[n].first = nodes.len() as u32;
            let mut at = from;
            while at < to {
                let Some(letter) = all[at].0.get(depth).copied() else { at += 1; continue };
                let end = at + all[at..to].partition_point(|p| p.0[depth] == letter);
                let best = |of: &[(Vec<char>, f32)]| of.iter().map(|p| p.1).fold(0.0, f32::max) * (depth + 1) as f32;
                let ends = at + all[at..end].partition_point(|p| p.0.len() == depth + 1);
                nodes.push(Node { letter, first: 0, gain: best(&all[at..end]), whole: best(&all[at..ends]) });
                ranges.push((at, end, depth + 1));
                at = end;
            }
            n += 1;
        }
        nodes.push(Node { letter: ' ', first: nodes.len() as u32, gain: 0.0, whole: 0.0 });
        Phrases { nodes }
    }

    fn next(&self, node: u32, letter: char) -> Option<u32> {
        let (from, to) = (self.nodes[node as usize].first as usize, self.nodes[node as usize + 1].first as usize);
        self.nodes[from..to].binary_search_by(|n| n.letter.cmp(&letter)).ok().map(|at| (from + at) as u32)
    }

    /// Goes on with a token's text.
    pub(crate) fn follow(&self, f: &mut Follow, token: &str) {
        for c in token.chars().filter_map(plain) {
            if c == ' ' && f.space {
                continue;
            }
            f.space = c == ' ';
            if !c.is_alphanumeric() {
                let more = self.whole(f);
                f.kept += more;
                f.at[..f.count].iter_mut().for_each(|(_, kept)| *kept += more);
            }
            let old = *f;
            f.count = 0;
            for (node, kept) in old.at[..old.count].iter().copied().chain((old.prefix >= 0).then_some((0, 0.0))) {
                if let (Some(node), true) = (self.next(node, c), f.count < MOST) {
                    f.at[f.count] = (node, kept);
                    f.count += 1;
                }
            }
            if f.space {
                f.prefix = 2;
            } else if c.is_alphanumeric() {
                f.prefix = if old.prefix > 0 && PREFIXES.contains(c) { old.prefix - 1 } else { -1 };
            }
        }
    }

    /// The most that a phrase which ends here adds.
    fn whole(&self, f: &Follow) -> f32 {
        f.at[..f.count].iter().map(|(n, kept)| self.nodes[*n as usize].whole - kept).fold(0.0, f32::max)
    }

    /// What a path gained so far, or, at the `end` of the text, only for whole phrases.
    pub(crate) fn gain(&self, f: &Follow, end: bool) -> f32 {
        let part = f.at[..f.count].iter().map(|(n, kept)| self.nodes[*n as usize].gain - kept).fold(0.0, f32::max);
        f.kept + if end { self.whole(f) } else { part }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gain after some tokens, while the text goes on and at its end, in letters.
    fn gain(phrases: &[(&str, f32)], tokens: &[&str]) -> (f32, f32) {
        let p = Phrases::new(phrases.iter().copied());
        let mut f = Follow::default();
        tokens.iter().for_each(|t| p.follow(&mut f, t));
        let letters = |end| (p.gain(&f, end) / GAIN * 100.0).round() / 100.0;
        (letters(false), letters(true))
    }

    #[test]
    fn follows() {
        let names = [("דנה פרנק", 1.0), ("שמעון", 1.0), ("בן־דוד", 1.0), ("ג'ורג'", 1.0)];
        // A part of a name counts until something else comes, however the tokens split it.
        assert_eq!(gain(&names, &["▁ד", "נה"]), (3.0, 0.0));
        assert_eq!(gain(&names, &["▁דנה", "▁פר"]), (6.0, 0.0));
        assert_eq!(gain(&names, &["▁דנה", "▁פרנק"]), (8.0, 8.0));
        assert_eq!(gain(&names, &["▁דנה", "▁פרנק", "ל"]), (0.0, 0.0));
        assert_eq!(gain(&names, &["▁דנה", "▁הלכה"]), (0.0, 0.0));
        assert_eq!(gain(&names, &["▁דנה", ",", "▁פרנק"]), (0.0, 0.0));
        // A whole one counts for good, and each time.
        assert_eq!(gain(&names, &["▁דנה", "▁פרנק", ",", "▁שמעון", "▁ו"]), (13.0, 13.0));
        // Letters before it, and names that begin with such letters
        assert_eq!(gain(&names, &["▁", "ול", "שמעון"]), (5.0, 5.0));
        assert_eq!(gain(&names, &["▁ול", "דנה", "▁פרנק"]), (8.0, 8.0));
        assert_eq!(gain(&names, &["▁ש", "מעון"]), (5.0, 5.0));
        assert_eq!(gain(&names, &["▁כ", "דנה"]), (3.0, 0.0));
        assert_eq!(gain(&names, &["▁א", "שמעון"]), (0.0, 0.0));
        assert_eq!(gain(&names, &["▁כשל", "שמעון"]), (0.0, 0.0));
        // Signs, of which one that the phrase hasn't ends the word
        assert_eq!(gain(&names, &["▁\"", "בן", "-", "דוד", "\""]), (6.0, 6.0));
        assert_eq!(gain(&names, &["▁ג", "׳", "ורג", "'"]), (6.0, 6.0));
        assert_eq!(gain(&names, &["▁שמעון", "'", "▁"]), (5.0, 5.0));
        let names = [("AT&T", 1.0), ("St. John", 1.0), ("א.ב. כהן", 1.0), ("\u{200F}רות - \tגל\r", 1.0)];
        assert_eq!(gain(&names, &["▁at", "&", "T"]), (4.0, 4.0));
        assert_eq!(gain(&names, &["▁ATT"]), (0.0, 0.0));
        assert_eq!(gain(&names, &["▁St", ".", "▁John"]), (8.0, 8.0));
        assert_eq!(gain(&names, &["▁א", ".", "ב", ".", "▁כהן"]), (8.0, 8.0));
        assert_eq!(gain(&names, &["▁רות", "▁-", "▁גל"]), (6.0, 6.0));
        assert_eq!(gain(&names, &["▁רות", "-", "גל"]), (6.0, 6.0));
    }

    #[test]
    fn weighs() {
        // A phrase within another counts once, and the best weight of the same phrase counts.
        let names = [("דנה", 0.5), ("דנה פרנק", 1.0), ("פרנק", 0.5), ("דנה", 0.25), ("", 1.0), ("אבי", 0.0)];
        assert_eq!(gain(&names, &["▁דנה", "▁"]), (4.0, 1.5));
        assert_eq!(gain(&names, &["▁דנה", "▁הלכה"]), (1.5, 1.5));
        assert_eq!(gain(&names, &["▁דנה", "▁פרנק", "▁"]), (8.0, 8.0));
        assert_eq!(gain(&names, &["▁אבי"]), (0.0, 0.0));
        assert_eq!(gain(&[], &["▁אבי"]), (0.0, 0.0));
        assert_eq!(gain(&[("אבי", f32::NAN), ("דן", -1.0), ("גד", f32::INFINITY)], &["▁אבי", "▁דן", "▁גד"]), (20.0, 20.0));
        // Of two that overlap, the first counts.
        assert_eq!(gain(&[("רות גל", 1.0), ("גל כהן", 1.0)], &["▁רות", "▁גל", "▁כהן"]), (6.0, 6.0));
    }
}
