use paia-core::Pretrainer;

fn main() {
	let mut trainer = Pretrainer::new();
	trainer.add_file("corpus.txt")?;
	trainer.add_file("doc.txt")?;

	let model = trainer.build();
	model.save("model.paia");
}
