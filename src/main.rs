use paia_core::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let mut model = Model::new(3);
	
	// Mini pretrain
	for _ in 0..5 {
		model.learn("Je développe en Rust.");
		model.learn("Je développe en Python.");
	}

	model.learn("Rust est un langage système.");
	model.learn("Rust permet de contrôler la mémoire.");
	model.learn("J'adore Rust !");
	model.learn("J'adore programmer en Rust !");
	model.learn("Contrairement à Python qui est interprété, Rust est un langage compilé !");
	model.learn("En Python, la mémoire est gérée automatiquement, Rust permet de la manipuler tout en en étant protégé et C te laisse te débrouiller avec !");

	let prompt = String::from("J'adore ");

	println!("Prompt: {prompt}");
	
	let probabilities = {
		model.generate(&prompt, 8)
	};

	println!("Generation: {probabilities}");

	model.save("model.model")?;
	
	let mut loaded = Model::load("model.model")?;
	
	println!(
		"Après rechargement {}",
		loaded.generate(&prompt, 8)
	);
	
	Ok(())
}
