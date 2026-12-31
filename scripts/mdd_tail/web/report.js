const nav = Array.from(document.querySelectorAll("nav a"));
const tops = nav.map(link => document.querySelector(link.hash));
function track() {
  let current = tops.filter(h => h.getBoundingClientRect().top <= 96).length - 1;
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 3) current = tops.length - 1;
  nav.forEach((a,i) => {
    a.classList.toggle("active", i === current);
    if (i === current) a.setAttribute("aria-current","location");
    else a.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll",track,{passive:true});
window.addEventListener("resize",track); window.addEventListener("load",track);
const dialog = document.getElementById("zoom");
const large = dialog.querySelector("img");
document.querySelectorAll(".expand").forEach(b => b.addEventListener("click",() => {
  const small = b.querySelector("img");
  large.src=small.src;large.alt=small.alt;
  dialog.showModal();large.parentNode.scrollTo(0,0);
}));
dialog.addEventListener("click",e => {if (e.target === dialog || e.target === large) dialog.close()});
document.getElementById("print").addEventListener("click",() => window.print());
