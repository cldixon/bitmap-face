import { mount } from "svelte";
import "./app.css";
import App from "./App.svelte";
import { idle } from "./lib/idle";

mount(App, { target: document.getElementById("app")! });
idle();
