// Interactivity: sync range sliders with number inputs
document.addEventListener('DOMContentLoaded', function(){
	const sliders = document.querySelectorAll('input[type="range"][data-target]');
	sliders.forEach(s => {
		const targetId = s.getAttribute('data-target');
		const num = document.getElementById(targetId);
		if(!num) return;
		// initialize
		num.value = s.value;
		s.addEventListener('input', () => { num.value = s.value; });
		num.addEventListener('input', () => { s.value = num.value; });
	});

	// Add simple visual enhancement on results page: animate prob bars
	const fills = document.querySelectorAll('.prob-fill');
	fills.forEach(f => {
		const w = f.style.width;
		f.style.width = '0%';
		setTimeout(()=> f.style.width = w, 120);
	});
});
