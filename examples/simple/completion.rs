use paia-core::Model;

fn main() {
	let mut model = Model::new();
	
	model.learn("Yo how are you?");

	let response = model.simple_completion("Yo");

	println!("{response}");
}
