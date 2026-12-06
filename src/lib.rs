use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type TokenId = u32;

// --- Tokenizer ---

#[derive(Serialize, Deserialize)]
pub struct Tokenizer {
	vocabulary: HashMap<String, TokenId>,
	reverse_vocabulary: Vec<String>,
}

impl Tokenizer {
	pub fn new() -> Self {
		Self {
			vocabulary: HashMap::new(),
			reverse_vocabulary: Vec::new(),
		}
	}

	fn split_text(text: &str) -> Vec<String> {
		let mut result = Vec::new();
		let mut current = String::new();
	
		for ch in text.chars() {
			if ch.is_alphanumeric() || ch == '_' {
				current.push(ch);
			} else if (ch == '\'' || ch == '`') && !current.is_empty() {
				current.push(ch);
			} else {
				if !current.is_empty() {
					result.push(std::mem::take(&mut current));
				}
				
				if !ch.is_whitespace() {
					result.push(ch.to_string());
				}
			}
		}
		
		if !current.is_empty() {
			result.push(current);
		}
		
		result
	}

	pub fn encode(&mut self, text: &str) -> Vec<TokenId> {
		let words = Self::split_text(text);
		let mut output = Vec::new();
		
		for word in words {
			let id = if let Some(&id) = self.vocabulary.get(&word) {
				id
			} else {
				let id = TokenId::try_from(self.reverse_vocabulary.len())
					.expect("Vocabulary exceeds TokenId capacity.");
				
				self.vocabulary.insert(word.clone(), id);
				self.reverse_vocabulary.push(word);
				
				id
			};
			output.push(id);
		}
		
		output
	}

	pub fn decode(&self, tokens: &[TokenId]) -> String {
		let mut output = String::new();

			for &id in tokens {
				let Some(token) = self.reverse_vocabulary.get(id as usize) else {
					continue;
        			};

        		let no_space_before = matches!(
            			token.as_str(),
            			"." | "," | "!" | "?" | ";" | ":" | ")" | "]" | "}"
        		);

        		let no_space_after_previous =
            			output.ends_with('(')
            			|| output.ends_with('[')
            			|| output.ends_with('{');

        		if !output.is_empty()
            			&& !no_space_before
            			&& !no_space_after_previous
        		{
            			output.push(' ');
        		}

        		output.push_str(token);
    		}
    		output
	}
}

impl Default for Tokenizer {
	fn default() -> Self {
		Self::new()
	}
}


// --- Model ---

#[derive(Serialize, Deserialize)]
pub struct Model {
	tokenizer: Tokenizer,
	
	// Context -> Next token -> Occurences
	sequences: HashMap<Vec<TokenId>, HashMap<TokenId, u64>>,

	max_context: usize,
}

impl Model {
	pub fn new(max_context: usize) -> Self {
		Self {
			tokenizer: Tokenizer::new(),
			sequences: HashMap::new(),
			max_context: max_context.max(1),
		}
	}

	// Sequence extraction + frequency counting

	pub fn learn(&mut self, text: &str) {
		let tokens = self.tokenizer.encode(text);
		
		for i in 0..tokens.len() {
			for size in 1..=self.max_context {
				if i < size {
					continue
				}

			let context = tokens[i - size..i].to_vec();
			let next_token = tokens[i];

			let counter = self.sequences
				.entry(context)
				.or_default()
				.entry(next_token)
				.or_insert(0);

			*counter = counter.saturating_add(1);
			}
		}
	}

	// Context matching

	fn find_context(
		&self,
		tokens: &[TokenId],
	) -> Option<&HashMap<TokenId, u64>> {
		let limit = self.max_context.min(tokens.len());
		
		for size in (1..=limit).rev() {
			let context = &tokens[tokens.len() - size..];
			if let Some(candidates) = self.sequences.get(context) {
				return Some(candidates);
			}
		}
		
		None
	}

	// Probability calculation
	pub fn probabilities(
		&self,
		context: &[TokenId],
	) -> Option<Vec<(TokenId, f64)>> {
		let candidates = self.find_context(context)?;
		
		let total: u64 = candidates
			.values()
			.copied()
			.sum();
		
		if total == 0 {
			return None;
		}

		let mut result: Vec<(TokenId, f64)> = candidates
			.iter()
			.map(|(&token, &count)| {
				(token, count as f64 / total as f64)
			})
			.collect();
		
		result.sort_by(|a, b| b.1.total_cmp(&a.1));
		
		Some(result)
	}

	// Inference
	
	pub fn generate(
		&mut self,
		prompt: &str,
		max_tokens: usize,
	) -> String {
		let mut output = self.tokenizer.encode(prompt);
	
		for _ in 0..max_tokens {
			let next_token = {
				let Some(candidates) = self.find_context(&output) else {
					break;
				};
				
				candidates
					.iter()
					.max_by(|a, b| a.1.cmp(b.1))
					.map(|(&token, _)| token)
			};
			
			let Some(token) = next_token else {
				break;
			};
			
			output.push(token);
		}
		
		self.tokenizer.decode(&output)
	}

	pub fn save(
		&self,
		path: &str
	) -> Result<(), Box<dyn std::error::Error>> {
		let bytes = bincode::serde::encode_to_vec(
			self,
			bincode::config::standard(),
		)?;
		
		std::fs::write(path, bytes)?;
		
		Ok(())	
	}

	pub fn load(
		path: &str,
	) -> Result<Self, Box<dyn std::error::Error>> {
		let bytes = std::fs::read(path)?;
		
		let (model, _): (Self, usize) = 
			bincode::serde::decode_from_slice(
				&bytes,
				bincode::config::standard(),
			)?;
		
		Ok(model)
	}
}
